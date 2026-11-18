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

## Step 4 kill criterion (written before any Step 4 GPU job, 01:05)

Closed loop at k = 3 on Bistro interior fast_turn (held out from decoder training), seed 0, 149 frames.
Every method is scored by LPIPS of its displayed frame against the full SD VAE decode of the same
latent (fidelity) and by flicker and tLPIPS on valid pixels (stability). Curves: full VAE + TAA over
alpha in {0.1, 0.2, 0.4} (alpha = weight of the current frame), temporal decoder over lam in
{0.25, 1, 4}.
- The temporal decoder **adds nothing** if, for every temporal decoder point, some point of the
  "full VAE + TAA" curve, or the linear interpolation between two adjacent TAA points, has flicker <=
  and LPIPS (vs same latent) <= that point. Then the fine tuned TAESD is kept as a speed result only,
  and the report says so.
- The temporal decoder **adds something** only if at least one of its points lies strictly below the
  TAA curve on both axes (lower flicker at equal or lower LPIPS), on fast_turn, and (if Step 3a passed)
  the same holds on the outdoor hold-out.
- `cond: latent` **holds** if its LPIPS vs same latent and its flicker are each within 10% of the same
  decoder with the image condition. Otherwise the speed path keeps the encode.

Choices:
- Decoder training data is the existing `data/gdec/` (k = 4 latents, seeds 0 and 1), not regenerated
  at k = 3: that saves about 25 minutes of local GPU. The mismatch can only hurt the learned decoders
  (conservative against the method being tested).
- Tiny decoder variants condition with the TAESD encoder (the speed path a real system would use); full
  VAE variants with the SD encoder. The reference is always the full VAE decode of each variant's own
  latent, so this choice does not bias fidelity.
- TAA feeds back: the displayed (blended) frame is the next frame's history, the same rule as for
  every decoder. One rule for all methods.
- Training runs on Kaggle (dataset `wpr-gdec-v1` = `data/gdec/`); evaluation and all timing on the
  local RTX 3070.
- `gdec_train.py` now caches training frames compactly (uint8 image, int8 G-buffer, float16 latent):
  about 3 MB per frame instead of 12.5 MB. The float32 cache (7.4 GB for 596 frames) is the likely
  cause of the low memory kill in the previous session.

## Step 3a result (01:12): passes, 3b proceeds

Run `runs/2026-11-19_005728_m2_input_sensitivity_bistro_ext` (30 frames, DowntownWest, RTX 3070).
LPIPS against the unmodified output, same history, same seed; ratio to this run's seed_only row:

| Input replaced by a constant | LPIPS mean | LPIPS median | / seed only |
|---|---|---|---|
| seed only (other seed) | 0.0600 | 0.0466 | 1.00 |
| normals | 0.0397 | 0.0302 | 0.66 |
| base colour | 0.4231 | 0.4581 | 7.05 |
| roughness | 0.0022 | 0.0009 | 0.04 |
| metallic | 0.0031 | 0.0015 | 0.05 |
| irradiance | 0.0038 | 0.0009 | 0.06 |
| depth (per frame mean depth) | 0.0445 | 0.0186 | 0.74 |

Against the criterion: base colour moves the output 7.05x the seed difference (> 2x), and the contact
sheet `docs/m2/ext_contact_6.jpg` shows the street, facades, bollards and archway on all six frames.
Not garbage. Outdoors, as indoors, only base colour exceeds the seed difference; depth (0.74x) and
normals (0.66x) are below it. Note the difference to Gate 0 Part 3: there, a constant **white** depth
(everything at the near plane) was clearly worse (0.468 vs 0.369 against the Cycles stand-in); here a
constant **mean** depth is not. So the model reacts to a wrong global depth scale, not to the spatial
depth structure.

Next on the local GPU: render the 150 frame exterior pack (`scripts/render_ext_pack.sh`, all three
trajectories from the Gate 0 street view). Kill / skip rule for the render: if Blender fails twice on a
trajectory (for example host memory), that trajectory is skipped and 3b runs on what rendered.
