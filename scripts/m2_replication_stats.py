"""Replication prep for the outdoor fast_turn result (preregistered in docs/SESSION_LOG.md, 2026-11-19 16:xx).

  python scripts/m2_replication_stats.py ci     <oracle run dir>             step 1: ACF chosen block bootstrap
  python scripts/m2_replication_stats.py chance <oracle run dir> [...]       step 2: expected |rho| >= 0.5 by chance

Block length rule (fixed before the replication data exist): the Politis and White (2004) automatic block
length for the moving block bootstrap, with the Patton, Politis and White (2009) correction, computed on the
ranks of the feature series and of the target series separately; the larger of the two, rounded up, capped at
n / 3. Rho is Spearman; the interval is the 2.5 / 97.5 percentile of 2000 resamples, seed 0 (as references.py).

Chance null: circular shift of the feature series against the target series (every shift that moves it by at
least one block), which keeps both series' autocorrelation and breaks their alignment. P(|rho| >= 0.5) under
that null, summed over every correlation computed, is the expected number of chance hits (linearity of
expectation; the tests are dependent, so this is an expectation, not a count of independent trials).
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from wpr import runlog
from wpr.eval import references as ref

FEATURES3 = ("frac_disoccluded", "depth_edge_density", "frac_valid")
SIGN = {"frac_disoccluded": 1, "depth_edge_density": 1, "frac_valid": -1}


def rows(d):
    with open(Path(d) / "frames.csv") as f:
        r = list(csv.DictReader(f))
    return {k: np.array([float(x[k]) if x[k] not in ("", "nan") else np.nan for x in r]) for k in r[0]}


def targets(c):
    """Same targets as oracle_v2.analyze_rows: oracle k at each threshold (references.oracle_k) and R_k3."""
    n = len(c["frame"])
    rws = [{k: v[i] for k, v in c.items()} for i in range(n)]
    t = {f"oracle_{m}x": np.array([ref.oracle_k(r, m, ref.KS) for r in rws], float) for m in ref.THRESHOLDS}
    t["R_k3"] = c["R_k3"]
    return t


def pw_block(x):
    """Politis-White / Patton-Politis-White optimal block length for the moving (= circular) block bootstrap."""
    x = np.asarray(x, float)
    n = len(x)
    x = x - x.mean()
    kn = max(5, int(math.ceil(math.sqrt(math.log10(n)))))
    mmax = int(math.ceil(math.sqrt(n))) + kn
    bmax = int(math.ceil(min(3 * math.sqrt(n), n / 3)))
    c = 2.0
    v = np.dot(x, x) / n
    if v == 0:
        return 1
    acf = np.array([np.dot(x[: n - k], x[k:]) / n / v for k in range(mmax + kn + 1)])
    bound = c * math.sqrt(math.log10(n) / n)
    mhat = None
    for m in range(1, mmax + 1):
        if np.all(np.abs(acf[m + 1 : m + 1 + kn]) < bound):
            mhat = m
            break
    if mhat is None:
        mhat = mmax
    M = min(2 * mhat, mmax)
    cov = acf * v
    lam = lambda t: 1.0 if abs(t) <= 0.5 else (2 * (1 - abs(t)) if abs(t) <= 1 else 0.0)  # noqa: E731
    G = sum(lam(k / M) * abs(k) * cov[abs(k)] for k in range(-M, M + 1))
    g0 = sum(lam(k / M) * cov[abs(k)] for k in range(-M, M + 1))
    D = 4.0 / 3.0 * g0**2
    if D <= 0:
        return 1
    b = (2 * G**2 / D) ** (1 / 3) * n ** (1 / 3)
    return int(min(max(1, math.ceil(b)), bmax))


def block_for(x, y):
    return min(max(pw_block(rankdata(x)), pw_block(rankdata(y))), len(x) // 3)


def rho(x, y):
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def mbb_ci(x, y, block, n_boot=2000, seed=0):
    n = len(x)
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n - block + 1)
    nb = int(math.ceil(n / block))
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, nb)])[:n]
        r = rho(x[idx], y[idx])
        if r == r:
            vals.append(r)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def shift_null_p(x, y, thr=0.5, min_shift=1):
    n = len(x)
    rs = [rho(np.roll(x, s), y) for s in range(min_shift, n - min_shift + 1)]
    rs = np.array([r for r in rs if r == r])
    return float(np.mean(np.abs(rs) >= thr)) if len(rs) else float("nan")


def cmd_ci(d):
    c = rows(d)
    t = targets(c)
    old = json.loads((Path(d) / "analysis.json").read_text())["spearman"]
    out = {}
    for f in FEATURES3:
        for tg in ("oracle_0.5x", "oracle_1.0x", "R_k3"):
            x, y = c[f], t[tg]
            b = block_for(x, y)
            r = rho(x, y)
            lo, hi = mbb_ci(x, y, b)
            o = old[f][tg]
            out[f"{f}|{tg}"] = {"rho": r, "block": b, "ci": [lo, hi], "block_pw_feature": pw_block(rankdata(x)),
                                "block_pw_target": pw_block(rankdata(y)), "old_block10": o}
            print(f"{f:20s} {tg:12s} rho {r:+.3f}  block {b:3d}  CI [{lo:+.3f}, {hi:+.3f}]   "
                  f"(block 10: {o[0]:+.3f} [{o[1]:+.3f}, {o[2]:+.3f}])", flush=True)
    return out


def cmd_chance(dirs):
    per, tot, hits, naive = [], 0.0, 0, 0.0
    for d in dirs:
        c = rows(d)
        t = targets(c)
        an = json.loads((Path(d) / "analysis.json").read_text())["spearman"]
        name = Path(d).name.split("_m2_oracle_")[-1]
        for f, e in an.items():
            for tg, (r, _, _) in e.items():
                if r != r or tg not in t:
                    continue
                x, y = c[f], t[tg]
                b = block_for(x, y)
                p = shift_null_p(x, y, 0.5, b)
                n = int(np.sum(~np.isnan(x) & ~np.isnan(y)))
                pn = math.erfc(math.atanh(0.5) / math.sqrt(1.06 / (n - 3)) / math.sqrt(2))  # Fisher z, Spearman var 1.06/(n-3)
                tot += p
                naive += pn
                hits += abs(r) >= 0.5
                per.append({"traj": name, "feature": f, "target": tg, "rho": r, "block": b, "p_null_abs_ge_0.5": p})
    print(f"correlations: {len(per)}; observed |rho| >= 0.5: {hits}; expected by chance: shift null {tot:.2f}, "
          f"iid null {naive:.2e}", flush=True)
    return {"n": len(per), "observed": int(hits), "expected_shift_null": tot, "expected_iid_null": naive, "rows": per}


if __name__ == "__main__":
    mode = sys.argv[1]
    res = cmd_ci(sys.argv[2]) if mode == "ci" else cmd_chance(sys.argv[2:])
    run_dir = runlog.new_run(f"m2_replication_prep_{mode}", {"mode": mode, "inputs": sys.argv[2:], "n_boot": 2000,
                                                             "seed": 0, "block_rule": "Politis-White max(feature, target)"})
    out = run_dir / "summary.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)
