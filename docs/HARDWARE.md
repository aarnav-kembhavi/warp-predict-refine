# HARDWARE.md

One row per team machine, filled in Sprint 0 from `scripts/smoke_test.py`. Smoke test timings are for
orientation only. **All latency numbers in the report come from Person 1's card** with the full timing
protocol (TEAM_PLAN.md Section 5, rule 1).

| Person / track | GPU | VRAM | smoke test s/frame (fp16, 10 steps) | peak VRAM reserved | Driver / OS | Notes |
|---|---|---|---|---|---|---|
| Person 1 / D | RTX 3070 Laptop GPU | 8 GB | not yet run (full protocol: 2.38 s median, `runs/2026-11-11_223117_p0_hillside_sponza_fp16_profile`) | 4.95 GB (same run) | 546.30 / Windows 11 + WSL2 Ubuntu 22.04 | Lenovo Legion 5, timing card |
| Person 2 / E | RTX 3070 (to confirm) | | | | | |
| Person 3 / G | (to report) | | | | | fp16 inference needs ~5 GB; with 4 GB, Track G only |
