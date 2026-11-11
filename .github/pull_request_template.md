## What

<!-- One or two sentences. Which track (G / D / E), core work or exploration? -->

Track: <!-- track-g | track-d | track-e | exploration | gate -->

## Why

<!-- Link the PLAN.md phase / TEAM_PLAN.md sprint item, issue, or docs/explorations note. -->

## Evidence

<!-- Every number must come from a run under runs/ (PLAN.md rule 1). Give run ids and the
     results/<person>/<run_id>.json files added. Quality at BOTH delta = 0.126 and delta = 0.063.
     Write "not measured" for anything not measured. Latency only from Person 1's card. -->

## Checklist

- [ ] Tests pass (`bash scripts/wsl_run.sh python -m pytest`)
- [ ] No weights, assets, `data/` or `runs/` files committed
- [ ] Touches only my track's directories, or the owning track's reviewer is requested
- [ ] Does not change `docs/INTERFACES.md` (or: all three owners approve, version bumped)
- [ ] Thresholds were fixed before held out data was looked at (if applicable)
- [ ] `docs/RESULTS.md` / `docs/CONTRIBUTIONS.md` updated if this lands a result
