# results/

Small per run result files, committed by pull request (TEAM_PLAN.md Section 5, rule 3).

```
results/<person>/<run_id>.json      one file per run
```

- `<person>`: `person1`, `person2`, `person3` (or your GitHub handle, agreed in Sprint 0).
- `<run_id>`: the name of the run directory under `runs/` that produced it.
- The schema is owned by Track E (`docs/INTERFACES.md` Section 5). It includes the `runs/index.csv`
  columns and metrics at both `delta = 0.126` and `delta = 0.063`.
- Heavy outputs (frames, videos, per frame tensors) stay local or on a shared drive. `runs/` is never committed.
