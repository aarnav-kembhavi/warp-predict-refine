"""Analysis of E1, E2, E3 from the revision jobs (docs/PREREG_REVISION.md). CPU only.

  python scripts/revision_analyze.py            -> docs/revision_csv/*.csv and docs/revision_csv/analysis.json

Inputs per trajectory: the new job output (`floors.csv`, `e3.csv` in runs/kaggle/rev-*/runs/<run>/) and the existing same-seed oracle run
`frames.csv` (step effects k = 1..8, FREEZE, BLUR, features) of the same trajectory (LPIPS numerators).
"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd



def spearman(x, y) -> float:  # same as wpr.eval.references.spearman (copied to keep this script free of torch)
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    return float(spearmanr(x, y, nan_policy="omit").correlation)


def block_bootstrap_ci(x, y, block: int = 10, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):  # copy of references.block_bootstrap_ci
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 2 * block:
        block = max(1, n // 4)
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n - block + 1)
    nb = int(math.ceil(n / block))
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, nb)])[:n]
        r = spearman(x[idx], y[idx])
        if r == r:
            vals.append(r)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "revision_csv"
NZ = 0.01          # near zero floor (E1)
NZ_CL = 0.02       # near zero closed loop floor (E3)
TH = (0.5, 1.0, 2.0)
KS = (1, 2, 3, 4, 6, 8)
OLD = {
    "int_slow_forward": "runs/kaggle/m2-oracle-slow-forward/runs/2026-11-18_192858_m2_oracle_bistro_int_slow_forward",
    "int_fast_turn": "runs/kaggle/m2-oracle-fast-turn/runs/2026-11-18_192900_m2_oracle_bistro_int_fast_turn",
    "int_static": "runs/kaggle/m2-oracle-static/runs/2026-11-18_192856_m2_oracle_bistro_int_static",
    "ext_slow_forward": "runs/kaggle/m2-oracle-ext-sf2/runs/2026-11-18_214802_m2_oracle_bistro_ext_slow_forward",
    "ext_static": "runs/kaggle/m2-oracle-st/runs/2026-11-19_222356_m2_oracle_bistro_ext_static",
    "ext_turn_A": "runs/kaggle/m2-oracle-ext-ft/runs/2026-11-19_093100_m2_oracle_bistro_ext_fast_turn",
    "ext_turn_B": "runs/kaggle/m2-oracle-ftb/runs/2026-11-19_205911_m2_oracle_bistro_ext_fast_turn_b",
    "ext_turn_C": "runs/kaggle/m2-oracle-c1/runs/2026-11-19_231624_m2_oracle_bistro_ext_fast_turn_c1",
}
NEW = {  # label -> kaggle kernel names (attempt 2 = rev2-*; attempt 1 failed on the DISTS weights and produced no data)
    "int_slow_forward": ["rev2-int-sf"], "int_fast_turn": ["rev2-int-ft"], "int_static": ["rev2-int-st"],
    "ext_slow_forward": ["rev2-ext-sf"], "ext_static": ["rev2-ext-st"], "ext_turn_A": ["rev2-ext-fta"], "ext_turn_B": ["rev2-ext-ftb"], "ext_turn_C": ["rev2-ext-ftc"],
}
FEATS = {"frac_disoccluded": +1, "depth_edge_density": +1, "frac_valid": -1}


def find_new(label_or_kernel):
    names = NEW.get(label_or_kernel, [label_or_kernel])
    hits = []
    for k in names:
        hits += glob.glob(str(REPO / "runs" / "kaggle" / k / "runs" / "*rev_*"))
    hits = sorted(h for h in hits if (Path(h) / "floors.csv").exists())
    return Path(hits[-1]) if hits else None


def stat(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(n=0, mean=np.nan, p10=np.nan, median=np.nan, p90=np.nan)
    return dict(n=len(x), mean=float(x.mean()), p10=float(np.percentile(x, 10)), median=float(np.median(x)), p90=float(np.percentile(x, 90)))


def oracle_k(steps, floor, m):
    """steps: dict k -> array; smallest k with step <= m * floor, else 10."""
    out = np.full(len(floor), 10)
    for k in sorted(KS, reverse=True):
        out = np.where(steps[k] <= m * floor, k, out)
    return out


def hist(a):
    u, c = np.unique(a, return_counts=True)
    return {int(k): int(v) for k, v in zip(u, c)}


def load(label):
    old = pd.read_csv(REPO / OLD[label] / "frames.csv")
    d = find_new(label)
    if d is None:
        return None
    new = pd.read_csv(d / "floors.csv")
    assert len(old) == len(new) and (old["frame"].values == new["frame"].values).all(), label
    e3 = pd.read_csv(d / "e3.csv") if (d / "e3.csv").exists() else None
    return old, new, e3, d


def analyze():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"valid": [], "dist": [], "rk": [], "valtab": [], "frac": [], "oracle": [], "dec": [], "rep": [], "e2": [], "e2dec": [], "e3": [], "e3w": []}
    present = {}
    for label in OLD:
        x = load(label)
        if x is None:
            print("MISSING", label)
            continue
        present[label] = x
    for label, (old, new, e3, d) in present.items():
        run = d.name
        sf_cols = [f"f_lpips_s{s}" for s in range(1, 11)]
        F = new[sf_cols].values
        med = np.median(F, axis=1)
        f1_old = old["seed_floor"].values
        f1_new = new["f_lpips_s1"].values
        res["valid"].append(dict(traj=label, run=run, old_run=OLD[label], max_abs_floor_s1=float(np.abs(f1_old - f1_new).max()), max_abs_k3=float(np.abs(old["step_k3"].values - new["k3_lpips"].values).max()),
                                 max_abs_freeze=float(np.abs(old["freeze"].values - new["freeze_lpips"].values).max()), max_abs_blur=float(np.abs(old["blur"].values - new["blur_lpips"].values).max())))
        sd = F.std(axis=1, ddof=1)
        ratio = f1_old / med
        res["dist"].append(dict(traj=label, run=run, n_frames=len(med), **{f"median_floor_{k}": v for k, v in stat(med).items() if k != "n"}, **{f"single_s1_{k}": v for k, v in stat(f1_old).items() if k != "n"},
                                std_over_seeds_median=float(np.median(sd)), std_over_seeds_p90=float(np.percentile(sd, 90)), cv_median=float(np.median(sd / med)), cv_p90=float(np.percentile(sd / med, 90)),
                                ratio_s1_over_median_p10=float(np.percentile(ratio, 10)), ratio_s1_over_median_median=float(np.median(ratio)), ratio_s1_over_median_p90=float(np.percentile(ratio, 90)),
                                frac_ratio_outside_0p7_1p4=float(((ratio < 0.7) | (ratio > 1.4)).mean()), n_near_zero_median=int((med < NZ).sum()), n_near_zero_single=int((f1_old < NZ).sum()),
                                n_below_0p02_median=int((med < 0.02).sum()), floor_min_median=float(med.min())))
        steps = {k: old[f"step_k{k}"].values for k in KS}
        for tag, fl in (("single_s1", f1_old), ("median10", med)):
            ok = fl >= NZ
            for k in (1, 2, 3, 4, 6):
                r = steps[k] / np.where(ok, fl, np.nan)
                rc = steps[k] / np.maximum(fl, NZ)
                res["rk"].append(dict(traj=label, run=run, floor=tag, k=k, n_used=int(ok.sum()), n_excluded_near_zero=int((~ok).sum()), median=float(np.nanmedian(r)), p10=float(np.nanpercentile(r, 10)), p90=float(np.nanpercentile(r, 90)),
                                      frac_below_1=float(np.nanmean(r < 1)), frac_below_0p5=float(np.nanmean(r < 0.5)), clamped_frac_below_1=float((rc < 1).mean()), clamped_median=float(np.median(rc))))
            row = dict(traj=label, run=run, floor=tag, n_used=int(ok.sum()))
            for nm, v in (("freeze", old["freeze"].values), ("blur", old["blur"].values)):
                for t in TH:
                    row[f"{nm}_pass_{t}x"] = float(np.mean((v <= t * fl)[ok]))
            for t in TH:
                row[f"valid_{t}x"] = bool(row[f"freeze_pass_{t}x"] <= 0.10 and row[f"blur_pass_{t}x"] <= 0.10)
            res["valtab"].append(row)
            r3 = steps[3][ok] / fl[ok]
            res["frac"].append(dict(traj=label, run=run, floor=tag, n_used=int(ok.sum()), frac_R3_below_1=float((r3 < 1).mean()), frac_R3_below_0p5=float((r3 < 0.5).mean()), D3_three_steps_within_floor=bool((r3 < 1).mean() >= 0.90)))
            for t in TH:
                ok_k = oracle_k(steps, fl, t)[ok]
                h = hist(ok_k)
                mode = max(h.values()) / ok.sum()
                res["oracle"].append(dict(traj=label, run=run, floor=tag, threshold=f"{t}x", hist=json.dumps(h), mode_share=float(mode), constant=bool(mode >= 0.90)))
        # E4/D4: features vs oracle 0.5x (outdoor turns)
        if label.startswith("ext_turn"):
            for tag, fl in (("single_s1", f1_old), ("median10", med)):
                ok = fl >= NZ
                ok5 = oracle_k(steps, fl, 0.5)
                for f, sign in FEATS.items():
                    x = old[f].values[ok]
                    y = ok5[ok]
                    rho = spearman(x, y)
                    lo, hi = block_bootstrap_ci(x, y, block=20, n_boot=2000, seed=0)
                    res["rep"].append(dict(traj=label, run=run, floor=tag, feature=f, expected_sign=sign, rho=rho, ci_lo_block20=lo, ci_hi_block20=hi, passes_point_rule=bool(rho * sign >= 0.4)))
        # E2
        for met in ("lpips", "dists", "rmse"):
            for tag in ("single_s1", "median10"):
                fl = new[f"f_{met}_s1"].values if tag == "single_s1" else np.median(new[[f"f_{met}_s{s}" for s in range(1, 11)]].values, axis=1)
                ok = fl >= (NZ if met == "lpips" else 1e-4)
                r3 = new[f"k3_{met}"].values / np.where(ok, fl, np.nan)
                row = dict(traj=label, run=run, metric=met, floor=tag, n_used=int(ok.sum()), R3_median=float(np.nanmedian(r3)), R3_p10=float(np.nanpercentile(r3, 10)), R3_p90=float(np.nanpercentile(r3, 90)),
                           frac_R3_below_1=float(np.nanmean(r3 < 1)), D3_three_steps_within_floor=bool(np.nanmean(r3 < 1) >= 0.90))
                for nm in ("freeze", "blur"):
                    for t in TH:
                        row[f"{nm}_pass_{t}x"] = float(np.mean((new[f"{nm}_{met}"].values <= t * fl)[ok]))
                for t in TH:
                    row[f"valid_{t}x"] = bool(row[f"freeze_pass_{t}x"] <= 0.10 and row[f"blur_pass_{t}x"] <= 0.10)
                res["e2"].append(row)
        # E3
        if e3 is not None:
            q = e3["lpips_fast_b0a"].values / e3["floor_cl_a_b"].values
            ok = e3["floor_cl_a_b"].values >= NZ_CL
            t = e3["frame"].values
            wins = [(1, 30), (31, 60), (61, 90), (91, 120), (121, 149)]
            row = dict(traj=label, run=run, n_used=int(ok.sum()), n_near_zero_cl=int((~ok).sum()), spearman_t_q=float(spearman(t[ok], q[ok])), lpips_fast_median=float(np.median(e3["lpips_fast_b0a"])), floor_cl_median=float(np.median(e3["floor_cl_a_b"])))
            for a, b in wins:
                m = ok & (t >= a) & (t <= b)
                res["e3w"].append(dict(traj=label, run=run, window=f"{a}-{b}", n=int(m.sum()), q_median=float(np.median(q[m])) if m.any() else np.nan, lpips_fast_median=float(np.median(e3["lpips_fast_b0a"][m])) if m.any() else np.nan,
                                       floor_cl_median=float(np.median(e3["floor_cl_a_b"][m])) if m.any() else np.nan))
                row[f"q_median_{a}_{b}"] = float(np.median(q[m])) if m.any() else np.nan
            first, last = row["q_median_1_30"], row["q_median_91_149"] if "q_median_91_149" in row else float(np.median(q[ok & (t >= 91)]))
            last = float(np.median(q[ok & (t >= 91)]))
            row.update(q_median_first_1_30=first, q_median_last_91_149=last, rel_increase=(last - first) / first, drift_flag=bool((last - first) / first > 0.25))
            res["e3"].append(row)
    # decision changes (E1)
    dec = []
    for label in present:
        vt = {r["floor"]: r for r in res["valtab"] if r["traj"] == label}
        orc = {(r["floor"], r["threshold"]): r for r in res["oracle"] if r["traj"] == label}
        fr = {r["floor"]: r for r in res["frac"] if r["traj"] == label}
        for t in TH:
            a, b = vt["single_s1"][f"valid_{t}x"], vt["median10"][f"valid_{t}x"]
            dec.append(dict(traj=label, decision=f"D1 validity {t}x", single_s1=a, median10=b, changed=bool(a != b)))
            a, b = orc[("single_s1", f"{t}x")]["constant"], orc[("median10", f"{t}x")]["constant"]
            dec.append(dict(traj=label, decision=f"D2 oracle constant {t}x", single_s1=a, median10=b, changed=bool(a != b)))
        a, b = fr["single_s1"]["D3_three_steps_within_floor"], fr["median10"]["D3_three_steps_within_floor"]
        dec.append(dict(traj=label, decision="D3 R_3<1 on >=90% of frames", single_s1=a, median10=b, changed=bool(a != b)))
        d = fr["median10"]["frac_R3_below_1"] - fr["single_s1"]["frac_R3_below_1"]
        dec.append(dict(traj=label, decision="frac R_3<1 moved by >5 pp", single_s1=fr["single_s1"]["frac_R3_below_1"], median10=fr["median10"]["frac_R3_below_1"], changed=bool(abs(d) > 0.05)))
    rep = {}
    for r in res["rep"]:
        rep.setdefault((r["traj"], r["floor"]), []).append(r)
    for (tr, fl), rows in rep.items():
        pass
    for tr in sorted({r["traj"] for r in res["rep"]}):
        for fl in ("single_s1", "median10"):
            rows = [r for r in res["rep"] if r["traj"] == tr and r["floor"] == fl]
            res.setdefault("repdec", []).append(dict(traj=tr, floor=fl, all_three_pass=bool(all(r["passes_point_rule"] for r in rows))))
        a = [r for r in res["repdec"] if r["traj"] == tr and r["floor"] == "single_s1"][0]["all_three_pass"]
        b = [r for r in res["repdec"] if r["traj"] == tr and r["floor"] == "median10"][0]["all_three_pass"]
        dec.append(dict(traj=tr, decision="D4 replication rule (3 features |rho|>=0.4, expected signs)", single_s1=a, median10=b, changed=bool(a != b)))
    res["dec"] = dec
    for k, rows in res.items():
        if rows:
            pd.DataFrame(rows).to_csv(OUT / f"e_{k}.csv", index=False)
    (OUT / "analysis.json").write_text(json.dumps({k: v for k, v in res.items()}, indent=1, default=str))
    return res


if __name__ == "__main__":
    r = analyze()
    print({k: len(v) for k, v in r.items()})
