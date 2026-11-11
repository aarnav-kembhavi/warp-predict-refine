# CLAUDE.md

Project: Warp, Predict, Refine (WPR). Full plan in `PLAN.md`. Read it before working.

## Rules (copy of PLAN.md Section 0)

1. **Never invent a number.** Every figure in a report, table, or commit message must come from a logged run under `runs/`. If something was not measured, write "not measured".
2. **Stop at every gate.** Write the evidence to `docs/GATES.md`, summarise it, and wait for the human. Do not continue past a failed or unreviewed gate.
3. **Verify before relying.** Facts tagged `[U]` must be checked against the code or measured, and written to `docs/CONVENTIONS.md`, before any code depends on them.
4. **Config driven, seeded, logged.** One YAML config plus one seed per experiment, one directory `runs/<date>_<id>/` with config, git commit hash, per frame CSV, summary JSON. Never overwrite a run.
5. **Tests first for geometry.** Projection, rasterization, reprojection: write the test before the kernel.
6. **Frames stay on the GPU.** No PNG round trips and no `.cpu()` in any timed path.
7. **Small commits**, one logical change each. Update `docs/RESULTS.md` at the end of every phase.
8. **Do not expand scope.** The cut order in PLAN.md Section 6 only ever removes work.
9. **Thresholds are fixed before test data is seen.** Tune on training and validation trajectories only.

## Environment (how to run things)

- Repo lives on Windows at `C:\PROJECTS\PAGPCGVR`, seen from WSL as `/mnt/c/PROJECTS/PAGPCGVR`.
- All Python runs inside WSL2 Ubuntu 22.04, conda env `wpr` at `~/miniforge3/envs/wpr` (Miniforge, no sudo).
  Run with: `wsl -d Ubuntu -- bash scripts/wsl_run.sh <command...>` from the repo root.
- The distro's systemd is broken and cold boots time out. Keep it alive with a background
  `wsl -d Ubuntu -- sleep infinity` before running anything; do not call `systemctl`/`systemd-analyze` (they hang).
- Long jobs: `setsid nohup` inside a `wsl -d Ubuntu -- ...` call does NOT survive the call ending
  (WSL kills the session's processes). Run long jobs from a WSL terminal the human keeps open, or as a
  harness background task. `scripts/launch_detached.sh` only works from an interactive WSL shell.
- Git is run from Windows. Line endings are LF (`.gitattributes`).
- `third_party/FrameDiffuser` is a submodule and is never edited in place.
- Model weights and the Hugging Face cache live in the WSL filesystem (`~/wpr_models`, `~/.cache/huggingface`), not in the repo.
