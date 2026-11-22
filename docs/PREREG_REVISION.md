# PREREG_REVISION.md: preregistration for the paper revision experiments (branch exp/paper-revision)

Written and committed BEFORE any revision job was run. Never edited afterwards (any later change is a new dated section at the end, marked as an amendment; criteria above it stay).
Rules: no push, `main` untouched, every number written to a file names its run directory, same seed per frame across methods (`frame_seed(s, t) = s * 1_000_003 + t`), latency only from the local 3070 (E6 is the labelled T4 exception requested by the brief), heavy jobs on Kaggle T4, two attempts per step then move on and log, no questions.

## Common definitions (unchanged from docs/EVAL_PROTOCOL.md)

- Trajectories (8): interior slow_forward, fast_turn, static; exterior slow_forward, static, fast_turn A (the original outdoor turn, `fast_turn`), fast_turn B (`fast_turn_b`), fast_turn C (`fast_turn_c1`). 149 evaluated frames each (frames 1 to 149; frame 0 is the shared stand in). Interior uses the Hillside weights, exterior DowntownWest with `sky_inject: prev`.
- History h_t = B0's own 8 bit output at t-1 (B0 = 10 steps, seed 0, closed loop, full VAE). Reference B0_t. Floor of seed s: `f_t^(s) = d(10 steps, seed s, history h_t ; B0_t)`, noise and VAE posterior both from `frame_seed(s, t)`. The step runs use the seed 0 condition latent and noise.
- LPIPS = `lpips` 0.1.4 AlexNet. The existing runs (`runs/kaggle/m2-oracle-*`, E1 numerators) were produced on Kaggle T4 with the same code, so step effects k = 1, 2, 3, 4, 6, 8, FREEZE and BLUR numerators for LPIPS are taken from their `frames.csv` (same seed 0, same history). Validity check inside the new jobs: the recomputed seed 1 floor and step_k3 must match the stored values (max abs difference <= 1e-3); if not, the run is reported and the mismatch is stated (the new numerators are then used for that trajectory, never a mixture).
- FREEZE = d(h_t ; B0_t); BLUR = d(Gaussian sigma 2 px of B0_t ; B0_t).

## E1. Multi seed seed floor

- Seeds s = 1..10 per frame, 8 trajectories, all 149 frames. Median floor `m_t = median_s f_t^(s)`. Distribution reported: per trajectory mean, p10, median, p90 of `m_t`; per frame spread (std over s, coefficient of variation) summarised by median and p90 over frames; the ratio `f_t^(1) / m_t` (single seed over median) by quantiles and the fraction of frames outside [0.7, 1.4].
- Near zero floors: a frame is a "near zero floor frame" if `m_t < 0.01` (LPIPS). Primary statistics EXCLUDE those frames (R_k = NaN) and the count is reported per trajectory; the same statistics are also reported with the floor clamped at 0.01 (`R_k = step_k / max(m_t, 0.01)`) so the effect of the rule is visible.
- Recomputed with the median floor: R_k for k = 1, 2, 3, 4, 6 (median, p10, p90, fraction below 1); the FREEZE and BLUR validity table (fraction of frames passing 0.5x, 1x, 2x; a threshold is invalid if FREEZE or BLUR passes it on more than 10% of frames); the fraction of frames with R_3 < 1 and R_3 < 0.5; oracle k histograms at 0.5x, 1x, 2x (smallest k in {1, 2, 3, 4, 6, 8} with step effect <= m x floor, else 10).
- Acceptance decisions compared between the single seed floor (seed 1, as in the existing analysis) and the median floor, per trajectory:
  - D1 validity status (valid / invalid) of each of the three thresholds;
  - D2 the "constant" flag of oracle k (one value on >= 90% of frames) at each threshold;
  - D3 "three steps within the floor": fraction of frames with R_3 < 1 is >= 0.90 (yes / no);
  - D4 the outdoor replication rule on the three outdoor turns A, B, C: for fraction disoccluded, depth edge density, fraction valid, against oracle k at 0.5x, same signs as the original (+, +, -) and |Spearman rho| >= 0.4 (point estimates; the block bootstrap interval, block 20, 2000 resamples, seed 0, is reported but does not decide here).
  A decision "changes" if its yes/no value differs between the two floors, or, for D3 and the fractions, the fraction moves by more than 5 percentage points. All changes are listed; no change is also reported.

## E2. Second metric

- Same jobs as E1 (images are kept in memory). DISTS (`DISTS_pytorch`, full reference, lower is better) and linear space RMSE (the 8 bit display images decoded with the IEC sRGB EOTF; `rmse = sqrt(mean((a - b)^2))`; reported as PSNR_lin = -20 log10(rmse) as well; the ratio uses rmse, so a larger rmse is worse like LPIPS).
- For each metric d: floor with seed 1 and with the median over seeds 1..10; R_3 = d(k = 3 ; B0_t) / floor; FREEZE and BLUR ratios; table per trajectory: R_3 median (p10, p90), fraction R_3 < 1, FREEZE and BLUR pass fractions at 0.5x, 1x, 2x, validity status. Decisions D1 and D3 compared with the LPIPS version using the same floor type; "same decisions" means no yes/no flips and fractions within 5 percentage points.

## E3. Closed loop of the fast configuration

- Fast configuration: 3 steps, fine tuned tiny decoder `gdec_nog` (interior trained, the Salvage checkpoint, used on all 8 paths, exterior included), TAESD encode of the previous displayed frame as the condition, plain accumulation a = 0.4 (`taa_plain` with the exact reprojection), the displayed accumulated frame (8 bit) is the next history. Seed `frame_seed(0, t)`. Shared frame 0 with B0 loop a.
- Closed loop seed floor: two independent closed loops of B0, a (seed 0, frame 0 with seed 0) and b (seed 1, frame 0 with seed 1): `F_t = LPIPS(B0^a_t, B0^b_t)`. Normalised distance `q_t = LPIPS(fast_t, B0^a_t) / F_t`. If `F_t < 0.02` the frame is a near zero floor frame and is excluded from q statistics (count reported).
- Report per trajectory: q_t median per window (frames 1 to 30, 31 to 60, 61 to 90, 91 to 120, 121 to 149), the raw LPIPS and F_t, and Spearman(t, q_t). Drift is flagged if the median q in frames 91 to 149 exceeds the median q in frames 1 to 30 by more than 25% relative. Static paths are reported separately and in the summary.

## E4. Exterior decoder

- Training (Kaggle T4): closed loop k = 4 from noise, seeds 0 and 1, 149 frames, exterior slow_forward and exterior static (DowntownWest, `sky_inject: prev`), targets = full VAE decode of the same latent; model and hyperparameters identical to `gdec_nog` (`scripts/gdec_train.py --no-gbuffer`, 3000 iterations, batch 8, 256x256 crops, AdamW lr 2e-4 OneCycle, loss L1 + 0.5 LPIPS-VGG). The validation printed by the script is on a training path (logging only, no checkpoint selection, final model is used). None of turns A, B, C is in the training data.
- Evaluation on exterior turns A, B, C, from the fast configuration latents of E3 job (3 steps, TAESD encode condition, seed 0, history h_t = B0 output t-1) decoded by each decoder D in {stock TAESD, interior fine tuned (control), exterior fine tuned}: (i) LPIPS(decode_D(latent), full VAE decode of the same latent); (ii) `q_D = LPIPS(decode_D(latent), B0_t) / m_t` with the median floor of E1 (near zero floor frames excluded). The exterior decoder "improves" if its median (ii) is lower than the interior decoder's on at least 2 of the 3 turns and its median (i) is lower on at least 2 of the 3 turns.

## E5. Decomposition sensitivity

- `scripts/gate_a_demod.py` definitions unchanged (A = (1 - metallic) basecolor, S_raw clamp 4, masks, guide channels, M1, M2 shares), same data as Gate A (`data/gdec/<traj>/seed{0,1}_img`, interior slow_forward, fast_turn, static, 149 frames). Sweep guided filter radius in {4, 8, 16} and eps in {1e-4, 1e-3, 1e-2} (9 configurations). Validity check: the (8, 1e-3) configuration must reproduce the Gate A run `2026-11-20_162030_gate_a_demod_indoor` medians to 1e-3.
- Report per configuration and trajectory: M1 median, and the median flicker shares S_low, S_high, R (and the seed shares). "Fine scale > smooth holds" at a configuration if on BOTH slow_forward and static the median flicker share of S_high is larger than that of S_low; reported per configuration.

## E6. Relative latency on a T4 (if time remains)

- Kaggle T4, interior fast_turn, 20 warm up frames dropped, 129 timed, B0 (10 steps, full VAE) vs the fast stack (3 steps, gdec_nog, TAESD encode, plain accumulation a = 0.4, eager, no TensorRT), alternating B0, fast, B0, fast; p50 ratio B0 / fast reported with both p50 values, labelled T4, never compared with 3070 numbers.

## Closing deliverable

`docs/REVISION_RESULTS.md` (all results, run directories named) and CSVs under `docs/revision_csv/`; final section lists, per result, which paper claim it supports, weakens or leaves unchanged.
