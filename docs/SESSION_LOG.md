# SESSION_LOG.md: measurement-v2 session (started 2026-11-19 00:24)

Branch `exp/measurement-v2`, branched from `exp/noise-transport` at `e0627d6`. Unattended: choices are
logged here with the reason. Kill criteria are written here **before** each GPU step and results are
judged against them. No gate is signed. Nothing public is touched. Every number names its run.

## 00:24 start

- Working tree at start: `FABLE.md` is **empty on disk** (0 bytes; the committed version at `e0627d6`
  has 271 lines). This was not done by this session. Per instructions I do not revert it; I read it
  from git (`git show e0627d6:FABLE.md`) and never stage the file. Listed in the morning report.
- Windows RAM at start: 17.5 GB free of 31.8 GB. WSL limit 20 GB.
- The last session's Kaggle sweeps `lab-cache` (account 1) and `lab-xframe` (account 2) had finished;
  outputs fetched to `runs/kaggle/lab-cache/` and `runs/kaggle/lab-xframe/`. They are closed topics
  (feature caching) and are only cited in docs/CLAIMS.md.

Choices:
- **Branch base.** `exp/noise-transport`, not `main`: the lab runner, gdec code and Kaggle launcher this
  session needs live there. `main` is not touched.
- **Kaggle dataset v2.** `<user>/wpr-pack-v2` (private, all three accounts): the standard indoor pack,
  150 frames per trajectory, depth float32, other channels float16 (same reduction as v1, which had 60
  frames). `kaggle_launch.py --dataset` selects it.

## Step 1: the ruler

Code: `src/wpr/eval/references.py`, driver `scripts/oracle_v2.py`, tests `tests/test_references.py`
(4 of 4 pass). Protocol: `docs/EVAL_PROTOCOL.md`.

Choices:
- **History.** B0 is run closed loop (10 steps, seed 0) inside the same loop; every measurement of frame
  t uses B0's output at t-1 (8 bit) as history. The reference for frame t is B0's frame t itself.
- **Seeds.** Noise and VAE posterior both come from `frame_seed(seed, t)` (seed 0) or
  `frame_seed(1, t)` for the seed floor, as `render_frame` draws them. The k step runs reuse the seed 0
  condition latent and noise of that frame, so the only difference to B0 is the step count.
- **Oracle k.** Smallest k in {1, 2, 3, 4, 6, 8} with step effect <= m x seed floor of that frame; 10 if
  none (k = 10 is B0, step effect 0 by construction).
- **Bootstrap.** Moving block bootstrap over frames, block 10, 2000 resamples: consecutive frames are
  strongly correlated, so a frame-wise bootstrap would give intervals that are too narrow.
- **Runtime residual.** Not applicable in an open loop oracle (no controller, no time budget). Reported
  as not measured. Previous step count likewise.
- **Camera rotation.** Angle of the relative rotation, computed with atan2 (acos lost 3e-5 degrees of
  precision on a 3 degree turn in the unit test).
- **tLPIPS.** The spatial LPIPS map (AlexNet) between out_t and the warped previous output, averaged
  over valid pixels.

Smoke run (12 frames, fast_turn, RTX 3070): `runs/2026-11-19_005321_m2_oracle_bistro_int_fast_turn`.
Seed floor mean 0.072; R_k3 median 0.66; FREEZE R median 5.09 and BLUR R median 6.79, so neither passes
any of the 0.5x / 1x / 2x thresholds. The ruler rejects both sanity baselines. TAESD's decode of B0's
latent is 0.076 from the full VAE decode. Code path works end to end.

## Step 2 kill criterion (written before the run, 00:55)

Run: `configs/m2_oracle_bistro_int.yaml`, three trajectories x 150 frames, Hillside, fp16, seeds 0/1.
- If oracle k takes one value on >= 90% of frames at **all three** thresholds (0.5x, 1x, 2x seed floor)
  on **every** trajectory: indoor result = "step count does not matter beyond seed noise" (negative
  result, written up as such). Steps 3 and 4 proceed as planned.
- If oracle k is not constant at the strict threshold (0.5x) on some trajectory: report which features
  predict it (Spearman with 95% block bootstrap interval excluding 0). Then a feature "predicts" only if
  its interval excludes 0 and |rho| >= 0.5 (the Gate 4 bar from PLAN.md). That would reopen the
  original project.
- Validity check on the ruler itself: if FREEZE or BLUR passes a threshold on more than 10% of frames,
  that threshold is invalid for that trajectory and is reported as such, not used.

Execution choice: Kaggle T4, one trajectory per account, in parallel (dataset v2). Kaggle T4 is used for
fidelity only; no timing from it is reported. If a kernel has not started within about 60 minutes, that
trajectory is run locally on the RTX 3070 instead (logged).

Step 2 launched 00:56 on Kaggle: `aarnavkembhavi1/wpr-m2-oracle-slow-forward`,
`ashwin18522/wpr-m2-oracle-fast-turn`, `aakarshprabhu/wpr-m2-oracle-static` (dataset wpr-pack-v2).

## Step 3a kill criterion (written before the run, 00:57)

Run: `configs/m2_input_sensitivity_bistro_ext.yaml` (Bistro exterior street view, 30 frames, the only
exterior frames rendered so far; DowntownWest; same protocol as the indoor input sensitivity).
Contact sheet of 6 frames: frames 0, 5, 11, 17, 23, 29 of the existing Gate 0 Part 3 viewing run
`runs/2026-11-12_043359_p0_downtownwest_bistro_ext_gate0` (same weights, config and protocol, B0).
The output counts as **garbage** (skip 3b and 3c) if either:
- the scene layout (street, facades, archway) is not recognisable in the contact sheet, or
- replacing the base colour with a constant changes the output by less than 2x the seed_only row of
  this run (the model would not be following the scene at all).
Otherwise 3b proceeds. The table is judged against this run's own seed_only row, not the indoor 0.063
(the `ratio_to_floor` column in summary.json still uses 0.063 from the config and is ignored).
