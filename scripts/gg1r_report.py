"""Apply G-G1R (same thresholds and aggregation as G-G1) to a gate_a_demod run dir. python scripts/gg1r_report.py <run_dir>"""
import json, sys
d = json.load(open(sys.argv[1] + "/summary.json"))
rows, m1ok, fok = [], 0, 0
for tr in ("slow_forward", "fast_turn", "static"):
    r = d[tr]
    m1, fh = r["M1"]["median"], r["M2_flicker"]["high"]["median"]
    rows.append((tr, m1, fh, r["M2_flicker"]["low"]["median"], r["M2_flicker"]["R"]["median"], r["M3"]["raw"]["flicker"]))
    m1ok += m1 >= 0.90
    fok += fh >= 0.50
c1, c2 = m1ok >= 2, fok >= 2
verdict = "replicates" if (c1 and c2) else ("partial" if (c1 or c2) else "fails")
print(sys.argv[1])
for t, m1, fh, fl, fr, rf in rows:
    print(f"  {t:13s} M1 {m1:.3f}  flicker share S_high {fh:.3f} S_low {fl:.3f} R {fr:.3f}  raw flicker {rf:.4f}")
print(f"  M1 >= 0.90 on {m1ok}/3; S_high >= 0.50 on {fok}/3  ->  {verdict}")
json.dump({"rows": rows, "m1_pass_trajs": m1ok, "high_pass_trajs": fok, "verdict": verdict}, open(sys.argv[1] + "/gg1r.json", "w"), indent=1)
