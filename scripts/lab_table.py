"""Print the summary.json of lab runs as a table. Usage: python scripts/lab_table.py <run_dir> [<run_dir> ...]"""
import json
import sys
from pathlib import Path

for d in sys.argv[1:]:
    for f in sorted(Path(d).rglob("summary.json")):
        s = json.loads(f.read_text())
        b0 = s.get("B0", {}).get("ms_mean")
        print(f"\n{f.parent.name}  ({next(iter(s.values())).get('gpu', '?')})")
        print(f"{'variant':24s} {'lpips':>7s} {'last10':>7s} {'<=.126':>6s} {'<=.063':>6s} {'flicker':>8s} {'tlpips':>7s} {'ms':>6s} {'speedup':>7s}")
        for k, v in s.items():
            g = lambda n: v.get(n, float("nan"))  # noqa: E731
            print(f"{k:24s} {g('lpips'):7.4f} {g('lpips_last10'):7.4f} {g('within_primary'):6.2f} {g('within_strict'):6.2f} "
                  f"{g('flicker_l1'):8.4f} {g('tlpips'):7.4f} {g('ms_mean'):6.0f} {b0 / g('ms_mean') if b0 else float('nan'):7.2f}")
