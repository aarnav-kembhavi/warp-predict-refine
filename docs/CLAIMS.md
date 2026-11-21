# CLAIMS.md: every claim, its evidence, its status (measurement-v2, 2026-11-19)

One row per claim. **Status**: holds / fails / partial / pending / not measured. **Strength**: how much
weight the evidence carries.
- strong: protocol fixed beforehand, ≥ 149 frames, several trajectories or scenes, uncertainty given.
- moderate: protocol fixed, one scene or one trajectory, or no interval.
- weak: exploratory, partial run, or an old ruler that the measurement-v2 protocol supersedes.

All runs are on Bistro (CC BY 4.0) unless stated, with fp16 and the same seed per frame for every
method. Scenes, weights and rulers:
- Indoor is the Bistro interior with the Hillside weights. Outdoor is the Bistro exterior street with
  the DowntownWest weights.
- "Old ruler" means LPIPS against the closed-loop B0. That number mixes method error with seed
  divergence (`docs/EVAL_PROTOCOL.md`).
- "Same-history ruler" means the measurement-v2 protocol: R_k, the seed floor from the same history,
  and the FREEZE and BLUR validity rule.

Hardware: local timings are on the RTX 3070 Laptop; Kaggle timings are on a T4. The two are never put
in one comparison.

## A. Measurement (the methodological contribution)

| # | Claim | Evidence (run dirs) | Status | Strength |
|---|---|---|---|---|
| A1 | Closed-loop LPIPS against a stochastic baseline is dominated by seed divergence. The closed-loop seed floor (0.107) is 1.7× the same-history floor (0.063). | `runs/2026-11-11_233330_p0_hillside_sponza_fp16_noise_floor` (Sponza, 50 frames) | holds | moderate (one scene, retired asset) |
| A2 | Old ruler: `delta = 0.126` (2× the same-history floor) accepts a frozen frame on a static camera. | Track E branch `origin/track/e/core-evaluation-control`, runs not committed. Reproduced under the new ruler: static FREEZE R median 0.85, passes 1× on 85% and 2× on 99% of frames, `runs/kaggle/m2-oracle-static/runs/2026-11-18_192856_m2_oracle_bistro_int_static` | holds | strong (149 frames, reproduced) |
| A3 | Under the same-history ruler, FREEZE invalidates the 2× threshold on slow_forward and the 1× and 2× thresholds on static. BLUR (σ 2 px) never passes. Only 0.5× is valid on every indoor trajectory. | the three `runs/kaggle/m2-oracle-*/runs/*` dirs, `analysis.json` | holds | strong |
| A4 | Temporal metrics on valid pixels reject FREEZE under motion (fast_turn tLPIPS 0.367) but not on a static camera (tLPIPS 0.0066, flicker 0). Fidelity and temporal metrics must be read together. | `runs/kaggle/m2-oracle-fast-turn/...`, `runs/kaggle/m2-oracle-static/...` | holds | strong |
| A5 | The base colour flicker floor (resampling of the texture under reprojection) is 0.0129 on fast_turn, 0.0160 on slow_forward and 0.0000 on static. This is the lowest flicker any renderer can reach under this metric. | same runs | holds | strong |

## B. What the pretrained model uses (characterisation)

| # | Claim | Evidence | Status | Strength |
|---|---|---|---|---|
| B1 | Indoors the model uses base colour and nothing else above seed noise. Base colour is 7.4× the seed difference; normals 0.77×; metallic, depth, roughness and irradiance ≤ 0.31×. | `runs/2026-11-12_073025_p0_input_sensitivity_bistro_int` (30 frames); Sponza repeat `runs/2026-11-12_030425_p0_input_sensitivity` | holds | moderate (30 frames, one trajectory, two scenes agree) |
| B2 | Outdoors it is the same: base colour 7.05×, depth (per-frame mean) 0.74×, normals 0.66×, the rest ≤ 0.06×. | `runs/2026-11-19_005728_m2_input_sensitivity_bistro_ext` | holds | moderate |
| B3 | Outdoors the model reacts to a wrong global depth scale (constant white: 0.468 vs 0.369 against the frame 0 Cycles stand-in) but not to spatial depth structure (constant mean depth: 0.74× the seed difference). | `runs/2026-11-12_043102_p0c_bistro_ext_depth_constant_white`, `..._043021_p0c_bistro_ext_far400`, B2 run | holds | moderate (the 0C comparison has 16 frames and uses frame 0 only) |
| B4 | The autoregressive loop is only stable when the initial noise is decorrelated from the previous output. With fixed noise it freezes and collapses (fast_turn flicker 0.170 at alpha 0.8 vs 0.030 for B0), and the instability grows with noise correlation. | `runs/2026-11-16_201814_x_noise_transport_fast_turn`, `runs/kaggle/lab-noise/runs/*` (3 trajectories, 50 frames, T4) | holds | moderate (old ruler, 50 frames) |
| B5 | Geometry-transported (warped or world-anchored) noise is not a usable flicker fix. Fast_turn flicker drops 0.0301 → 0.0244 at +0.08 LPIPS from B0. On slow_forward and static the output diverges (0.27 / 0.47 LPIPS, still growing), and on slow_forward flicker rises (0.0374 vs 0.0231). | `runs/kaggle/lab-noise/runs/*` | **fails** (negative result) | moderate (old ruler, but the effect sizes are far above the floor) |

## C. The original project claim and its relatives (negative results)

### Step 2 indoor verdict (Bistro interior, 3 × 149 frames, same-history ruler)

**Indoors, step count matters beyond seed noise only below three steps.** Two steps exceed the seed floor
on 95% to 97% of frames. Three steps stay within it on 94% to 100%, and four on 100%.

Runs:
- `runs/kaggle/m2-oracle-slow-forward/runs/2026-11-18_192858_m2_oracle_bistro_int_slow_forward`
- `runs/kaggle/m2-oracle-fast-turn/runs/2026-11-18_192900_m2_oracle_bistro_int_fast_turn`
- `runs/kaggle/m2-oracle-static/runs/2026-11-18_192856_m2_oracle_bistro_int_static`

R_k = step effect / seed floor, as median (p10 to p90); fraction of frames with R_k < 1:

| | slow_forward | fast_turn | static |
|---|---|---|---|
| R_k2 | 1.42 (1.14 to 1.60); 4.7% | 1.39 (1.17 to 1.65); 2.7% | 1.98 (1.31 to 2.90); 4.7% |
| R_k3 | 0.60 (0.51 to 0.67); 100% | 0.62 (0.48 to 0.71); 100% | 0.62 (0.39 to 0.87); 94.0% |
| R_k4 | 0.33 (0.28 to 0.37); 100% | 0.33 (0.23 to 0.40); 100% | 0.27 (0.14 to 0.34); 100% |

Oracle k is the smallest k with step effect ≤ m × seed floor. It counts as **constant** when one value
covers ≥ 90% of frames. A threshold is *invalid* when FREEZE passes it on > 10% of frames.

| threshold | slow_forward | fast_turn | static |
|---|---|---|---|
| 0.5× | {3: 13, 4: 136}, 91%, **constant** | {3: 20, 4: 129}, 87%, not constant | {3: 32, 4: 116, 6: 1}, 78%, not constant |
| 1× | {2: 7, 3: 142}, 95%, **constant** | {2: 4, 3: 145}, 97%, **constant** | {2: 7, 3: 133, 4: 9}, 89%, not constant; *invalid* (FREEZE 85%) |
| 2× | {2: 148, 3: 1}, 99%, **constant**; *invalid* (FREEZE 100%) | {2: 149}, 100%, **constant** | {2: 81, 3: 68}, 54%, not constant; *invalid* (FREEZE 99%) |

The kill criterion ("constant at all three thresholds") is met on slow_forward only. Where oracle k does
vary, it is a one-step flip (3 vs 4 at 0.5×; 2 vs 3 at 1× and 2×).

**Second: features.** No geometry feature predicts that flip (C2 below): none reaches |rho| ≥ 0.5 with a
95% CI excluding 0.

| # | Claim | Evidence | Status | Strength |
|---|---|---|---|---|
| C1 | Warp start (begin denoising from the reprojected previous frame) beats from-noise sampling at equal steps. | Gate 3 provisional: `runs/2026-11-12_043738_gate3_bistro_int_slow_forward`, `..._051825_..._fast_turn`, `..._055924_..._static`. B2/B1 LPIPS ratio at N = 4 is 5.6 / 10.2 / 3.7, artefacts on all trajectories. Not fixed by tone matching (LPIPS stays 0.28, `scripts/x_tone_check.py` on `runs/2026-11-16_201814_...`). | **fails** | strong (149 frames × 3, large effect) |
| C2 | Geometry features predict the per-frame step count (oracle k). | Same-history oracle, indoor (Step 2). Oracle k at 0.5× (the only threshold valid on all three) is a 3-vs-4 flip: mode 91% / 87% / 78%. No feature reaches \|rho\| ≥ 0.5 with a 95% block-bootstrap CI excluding 0. Largest: fast_turn fraction valid vs R_k3, +0.44 [+0.15, +0.68]. Static has constant features, so all of its variation is model randomness. | **fails indoors** | strong (pre-registered bar, 3 × 149 frames, bootstrap CIs) |
| C2o | The same claim outdoors. | **slow_forward** (`runs/kaggle/m2-oracle-ext-sf2/runs/2026-11-18_214802_m2_oracle_bistro_ext_slow_forward`): only 0.5× is valid; oracle k {2: 10, 3: 48, 4: 89, 6: 2}; best feature +0.24 [+0.10, +0.43], so it fails. **fast_turn** (`runs/kaggle/m2-oracle-ext-ft/runs/2026-11-19_093100_m2_oracle_bistro_ext_fast_turn`): 0.5× and 1× are valid; three features meet the pre-registered bar, against oracle k at 0.5× and against R_k3. Fraction disoccluded +0.56 [+0.34, +0.67] and +0.62 [+0.38, +0.75]; depth edge density +0.53 [+0.30, +0.65] and +0.56 [+0.23, +0.71]; fraction valid −0.54 [−0.66, −0.30] and −0.63 [−0.77, −0.41]. Post hoc checks: the effect is in the step effect, not the seed floor; it is robust to bootstrap blocks of 10 to 50; there is no time trend; but it vanishes after removing a 21-frame running mean, so it is a view-segment effect. `docs/m2/forest_outdoor.png` | **holds on the original outdoor fast_turn only; not replicated on two new turns (final)**; fails on outdoor slow_forward | weak to moderate: one trajectory, one seed, a few independent view segments, CI lower bounds about 0.3; needs replication (second seed, a second outdoor turn) |
| C3 | Few steps from noise are indistinguishable from 10 steps. Indoors R_k3 < 1 on 100% / 100% / 94% of frames (median 0.60 / 0.62 / 0.62) and R_k2 > 1 on most frames (median 1.42 / 1.39 / 1.98). | the three `runs/kaggle/m2-oracle-*` dirs | holds | strong. Prior art: this is the known "few steps suffice" result (AlayaRenderer-Flash, RenderFlow train for it) |
| C4 | Cross-frame warped feature caching (DeepCache-style shallow pass) gives no useful gain. On fast_turn (3070) k4 XFXF is 0.050 at 546 ms vs k3 0.054 at 546 ms. On slow_forward and static (T4) k4 XFXF / FXXF are 0.054 / 0.122 at about 760 ms vs k3 0.076 / 0.136 at 790 ms: slightly better than k3 on both axes, but all differences are below the same-history seed floor, and no variant beats k4. | `runs/2026-11-16_204206_x_lab_xframe2_fast_turn`, `runs/kaggle/lab-xframe/runs/*`, `runs/kaggle/lab-cache/runs/*` | **fails as a contribution** (a gain under 1 seed floor, old ruler) | weak to moderate (old ruler, 50 frames) |
| C5 | A G-buffer guided tiny decoder beats a fine-tuned tiny decoder at 512². The guided decoder reaches val LPIPS 0.0455 vs 0.0431 for the no-G-buffer control (vs the full VAE on the same latent, fast_turn held out). Stock TAESD is 0.0580. | `data/gdec/gdec.pt.json`, control log in `FABLE.md` at commit `e0627d6`; finished control this session: `runs/kaggle/m2-gdec-nog-t025/runs/gdec/gdec_nog.gdec.json` (0.0442) | **fails** (the G-buffer adds nothing) | moderate (open loop, 30 validation frames, one room) |

### Outdoor fast_turn: block bootstrap from the autocorrelation, and the chance count (2026-11-19, replication prep)

Both computed before any replication run; rule preregistered in `docs/SESSION_LOG.md` ("Replication of outdoor
fast_turn: PREREGISTRATION"). Script `scripts/m2_replication_stats.py`.

**Step 1: block length from the autocorrelation (Politis and White 2004, Patton et al. 2009; 21 frames, not the 10
used before).** Run `runs/2026-11-19_233042_m2_replication_prep_ci`. Against oracle k at 0.5×:

| feature | rho | CI, block 10 (earlier) | CI, block 21 (autocorrelation) |
|---|---|---|---|
| fraction disoccluded | +0.56 | [+0.34, +0.67] | [+0.25, +0.65] |
| depth edge density | +0.53 | [+0.30, +0.65] | [+0.19, +0.64] |
| fraction valid | -0.54 | [-0.66, -0.30] | [-0.66, -0.26] |

Intervals widen (lower bounds fall by about 0.1) but still exclude 0. At oracle 1×, the bounds that sit nearest 0 fall to
+0.07 (disoccluded), +0.04 (depth edges) and -0.04 (fraction valid, upper end of [-0.67, -0.04]): all still exclude
0, barely. Verdict unchanged for 0.5× and R_k3 (lowest lower bound +0.12); 1× is marginal.

**Step 2: how many correlations, and how many |rho| >= 0.5 by chance.** Run
`runs/2026-11-19_233101_m2_replication_prep_chance`. We computed **123** feature-by-target correlations with a defined rho
(4 moving trajectories x 9 features x 4 targets = 144, minus 21 undefined where a feature is constant; indoor
static has every feature constant, so all its correlations are undefined and it contributes none). **9 reach |rho| >= 0.5, all on outdoor fast_turn.** Expected by chance:
- under independent frames: about 1e-8 (not credible: consecutive frames are strongly correlated);
- under a circular-shift null that keeps both series' autocorrelation: **0.56 expected hits in total**, of which
  0.50 are on outdoor fast_turn alone (36 tests there). Per test, P(|rho| >= 0.5 by chance) is about 0.0 for fraction
  valid, 0.06 for fraction disoccluded and **0.15 to 0.23 for depth edge density** against oracle 0.5× and R_k3.

Reading: 9 hits against about 0.6 expected is well above chance overall, but the 9 are three collinear features
on one trajectory, so they are about one piece of evidence, not nine. Depth edge density alone is not unusual
for a slow series of 149 frames (a 15 to 23% chance of |rho| >= 0.5 under the shift null). Fraction valid is the
strongest feature on this test. This is why the replication needs a new trajectory and not more correlations.

### Replication of outdoor fast_turn on a new turn (2026-11-20): FAILED

Run `runs/kaggle/m2-oracle-ftb/runs/2026-11-19_205911_m2_oracle_bistro_ext_fast_turn_b`; preregistered rule in `docs/SESSION_LOG.md`.

**Replication FAILED: on the new outdoor turn none of the three features reaches |rho| >= 0.4 against oracle k at 0.5x (|rho| 0.02 to 0.09), every interval includes 0, and fraction disoccluded has the wrong sign.**

| feature (sign expected) | oracle k 0.5x (DECIDING): rho [95% CI, block 20] | oracle 1x (reported) | R_k3 (reported) |
|---|---|---|---|
| fraction disoccluded (+) | **-0.06** [-0.35, +0.20] | -0.37 [-0.59, +0.03] | -0.19 [-0.48, +0.18] |
| depth edge density (+) | **+0.02** [-0.29, +0.27] | -0.20 [-0.47, +0.16] | -0.10 [-0.39, +0.25] |
| fraction valid (-) | **-0.09** [-0.41, +0.21] | -0.48 [-0.63, -0.06] | -0.24 [-0.51, +0.18] |

Limitations stated: the replication trajectory was rendered on Kaggle CPU (the original on a local RTX 3070 CUDA); on poses 0 to 60 the three features agree between the sources (Spearman 1.0000, max abs diff <= 5.7e-5) and FrameDiffuser output on poses 0 to 9 with the same seed and history differs by LPIPS 6e-6 (median 2.7e-4 of the seed floor), so the device does not matter. The new viewpoint is mostly sky (32 of 150 frames have no geometry) and the features barely move there (disocclusion at most 2%), so it did not exercise the features the way the original street did. C2o on outdoor fast_turn is now: **not replicated** (one trajectory positive, one failed replication; the original result stays reported with its post hoc qualifications).

### Final replication (2026-11-20): all three outdoor turns side by side

**Final replication FAILED: on the valid new turn C1, none of the three features reaches |rho| >= 0.4 against oracle k at 0.5x (disoccluded +0.21, depth edges +0.16, fraction valid -0.33), the signs agree with the original, and two of the three intervals include 0.**

| feature (expected sign) | oracle k 0.5x (DECIDING): rho [95% CI, block 18-20] | oracle 1x (reported) | R_k3 (reported) |
|---|---|---|---|
| fraction disoccluded (+) | **+0.21** [-0.05, +0.47] | +0.20 [-0.04, +0.41] | +0.33 [+0.06, +0.57] |
| depth edge density (+) | **+0.16** [-0.15, +0.45] | +0.16 [-0.10, +0.40] | +0.24 [-0.10, +0.53] |
| fraction valid (-) | **-0.33** [-0.46, -0.02] | -0.28 [-0.38, -0.04] | -0.52 [-0.64, -0.17] |

Validity criteria, preregistered before any candidate render (`docs/SESSION_LOG.md`): at most 5 all-sky frames, max fraction disoccluded >= 0.06, std >= half the original's (0.01755). Candidate C1 was chosen by a geometry-only scan and was the first candidate (C2 and C3 not rendered).

| | original fast_turn (positive) | fast_turn_b (failed, weak test) | C1 (final, valid test, failed) |
|---|---|---|---|
| run | `runs/kaggle/m2-oracle-ext-ft/runs/2026-11-19_093100_m2_oracle_bistro_ext_fast_turn` | `runs/kaggle/m2-oracle-ftb/runs/2026-11-19_205911_m2_oracle_bistro_ext_fast_turn_b` | `runs/kaggle/m2-oracle-c1/runs/2026-11-19_231624_m2_oracle_bistro_ext_fast_turn_c1` |
| render | local RTX 3070 CUDA | Kaggle CPU | Kaggle CPU |
| eye / forward | (-18.46, 2.07, 4.48) / (0.92, 0, 0.38) | (-34.46, 2.07, -51.52) / (0.71, 0, -0.71) | (57.54, 1.95, 32.48) / (-0.92, 0, -0.38) |
| all-sky frames of 150 (valid: <= 5) | 0 | 32 | 0 |
| fraction disoccluded: max (valid: >= 0.06) | 0.108 | 0.022 | 0.162 |
| fraction disoccluded: std (valid: >= 0.01755) | 0.035 | 0.006 | 0.035 |
| valid test? | yes | **no** | **yes** |
| oracle k at 0.5x histogram | {2: 3, 3: 34, 4: 107, 6: 5} | {2: 8, 3: 51, 4: 81, 6: 9} | {3: 19, 4: 120, 6: 10} |
| disoccluded vs oracle 0.5x (rho [CI]) | +0.56 [+0.25, +0.65] | -0.06 [-0.35, +0.20] | +0.21 [-0.05, +0.47] |
| depth edge density vs oracle 0.5x | +0.53 [+0.19, +0.64] | +0.02 [-0.29, +0.27] | +0.16 [-0.15, +0.45] |
| fraction valid vs oracle 0.5x | -0.54 [-0.66, -0.26] | -0.09 [-0.41, +0.21] | -0.33 [-0.46, -0.02] |
| disoccluded vs R_k3 (reported) | +0.62 [+0.34, +0.75] | -0.19 [-0.48, +0.18] | +0.33 [+0.06, +0.57] |
| preregistered pass rule | (the original) | fail | **fail** |
CIs: moving block bootstrap with Politis-White blocks (original: 21 frames; fast_turn_b: 19-21; C1: 18-20), 2000 resamples. Reading: the effect is positive in sign on both valid turns but shrinks from |rho| ~0.55 to ~0.2-0.33 on the new valid turn,
below the 0.4 bar; the one weak-test turn shows nothing. Not replicated; weak directional agreement only. The original result stays reported, with its post hoc qualifications (view-segment effect, one trajectory).

Outdoor static (descriptive only, `runs/kaggle/m2-oracle-st/runs/2026-11-19_222356_m2_oracle_bistro_ext_static`): the ruler is invalid at every threshold (FREEZE passes 15%/65%/93%), so its oracle k distribution is not interpreted. The question is closed.

## D. Decoder results (Step 4)

| # | Claim | Evidence | Status | Strength |
|---|---|---|---|---|
| D1 | Fine-tuned TAESD (no G-buffer) is closer to the full VAE than stock TAESD. Closed loop at k = 3, LPIPS vs the same latent: indoor fast_turn 0.0415 vs 0.0553; outdoor (not trained on) 0.0603 vs 0.0634. Flicker is lower on both. | `runs/kaggle/m2-dec-int/runs/2026-11-18_214940_m2_decoders_bistro_int_kaggle_fast_turn`, `runs/kaggle/m2-dec-ext/runs/2026-11-18_214824_m2_decoders_bistro_ext_kaggle_slow_forward` | holds indoors; marginal outdoors | moderate (one trajectory per scene) |
| D2 | A temporal tiny decoder (warped previous output + validity as input) lies below the full VAE + TAA curve on fidelity vs flicker. | Same runs; `docs/m2/dec_indoor_fast_turn.png`, `docs/m2/dec_outdoor_slow_forward.png`. Every temporal point (lam 0.25, 1, 4) is dominated by the TAA curve on both scenes. Indoors, at flicker 0.0243, TAA has LPIPS ≈ 0.011 vs 0.043. | **fails** (kill criterion of 01:04 met) | moderate (pre-registered; one trajectory per scene; the flicker metric favours TAA, see the SESSION_LOG caveats) |
| D3 | `cond: latent` (reuse the previous final latent as the ControlLoRA condition, no VAE encode) is within 10% on LPIPS and flicker. | Same runs. Holds indoors: VAE flicker 0.0269 vs 0.0274; fine-tuned TAESD LPIPS +6%. Outdoors: fine-tuned TAESD LPIPS +68%, VAE flicker −19%. | **fails** (holds indoors only) | moderate |
| D4 | Speed on the local RTX 3070 (fp16, fast_turn, 129 timed frames). B0 2374.6 ms p50 / 2435.0 ms p99. k3 full VAE 950.4 ms p50: 2.50× (same run). k3 fine-tuned TAESD 655.1 ms p50 / 710.7 ms p99: 1.54× over k3 full VAE (same run). At k = 3 with a tiny decoder the UNet is 75% of the frame and ControlNet 18%. | `runs/2026-11-19_041756_m2_speed_b0check_fast_turn`, `runs/2026-11-19_032344_m2_speed_fast_turn`, `docs/m2/stage_breakdown_3070.png` | holds (B0 to the fastest path, about 3.6×, crosses runs: an estimate only) | strong for within-run ratios |

### Decoder flicker on the same frames, open and closed loop (the human's item 2, 2026-11-19)

Indoor held-out fast_turn. **Open loop** fixes the stored k = 4 latent sequence (seed 0, 148 frames, fp32
decoders); only the decoder's own history feeds back. Run:
`runs/2026-11-19_094105_m2_decoder_flicker_openloop_fast_turn`. Its temporal rows reproduce the
training logs exactly (0.0242 / 0.0224 / 0.0132).

**Closed loop** is the k = 3 loop, where each method's displayed frame is the next frame's history. Run:
`runs/kaggle/m2-dec-int/runs/2026-11-18_214940_m2_decoders_bistro_int_kaggle_fast_turn`, 149 frames.

Base colour flicker floor (closed loop) is 0.0129. LPIPS is against the full VAE decode of the same
latent.

| decoder | open loop flicker | open loop LPIPS | closed loop flicker | closed loop LPIPS |
|---|---|---|---|---|
| full VAE | 0.0269 | 0 | 0.0274 | 0 |
| full VAE + TAA 0.4 | 0.0119 | 0.0554 | 0.0114 | 0.0543 |
| full VAE + TAA 0.2 | 0.0070 | 0.0950 | 0.0062 | 0.0915 |
| full VAE + TAA 0.1 | 0.0040 | 0.1276 | 0.0034 | 0.1215 |
| stock TAESD | 0.0277 | 0.0571 | 0.0289 | 0.0553 |
| fine-tuned TAESD (no G-buffer) | 0.0249 | 0.0438 | 0.0261 | 0.0415 |
| temporal lam 0.25 | 0.0242 | 0.0420 | 0.0255 | 0.0398 |
| temporal lam 1 | 0.0224 | 0.0451 | 0.0243 | 0.0428 |
| temporal lam 4 | 0.0132 | 0.0990 | 0.0187 | 0.0873 |

**Reading against the unchanged rule.** In both loops every temporal lam sits **above** the full VAE + TAA
curve. At equal flicker, TAA's LPIPS (by linear interpolation) is:

| | lam 0.25 | lam 1 | lam 4 |
|---|---|---|---|
| open loop, TAA vs temporal | 0.010 vs 0.042 | 0.017 vs 0.045 | 0.051 vs 0.099 |
| closed loop, TAA vs temporal | 0.006 vs 0.040 | 0.011 vs 0.043 | 0.030 vs 0.087 |

The temporal decoder therefore does not beat TAA. It is worse than TAA at equal flicker, not level with it.

The temporal decoders' flicker gain over the full VAE (lam 1: 0.0224 vs 0.0269 open loop) is mostly what the
plain fine-tuned TAESD already gives (0.0249). Fine-tuned TAESD remains the speed result (D1, D4).

## E. Speed facts already measured (Phase 0)

| # | Claim | Evidence | Status | Strength |
|---|---|---|---|---|
| E1 | B0 (10 steps, fp16, 3070) runs at 2378 ms p50 and 2460 ms p99. t_fixed is 347 ms, t_step 230 ms, f = 0.131, so 3 steps can be at most 2.55× faster. fp32 does not fit in 8 GB. | `runs/2026-11-11_223117_p0_hillside_sponza_fp16_profile`, `..._225026_..._fp32_profile` | holds | strong for that session. Later sessions measured B0 at 1.3 to 1.4 s per frame, so timings are only compared within one run. |
| E2 | At 4 steps the VAE is about half the frame: k4 with the SD VAE takes 680 ms and k4 with TAESD 605 ms (fast_turn, 3070). | `runs/2026-11-16_203505_x_lab_taesd_fast_turn` | holds | moderate (mean, not the 100-frame p50/p99 protocol) |

## F. Albedo/shading pivot, Gate A (2026-11-20): FAILED (negative result)

**Gate A fails (indoors; outdoor not measurable on existing runs): the low-frequency shading S_low holds at least 50% of both seed variance and flicker on only 1 of 3 trajectories (fast_turn), and the S_low temporal blend dominates colour TAA on 0 of 3.** Preregistered in `docs/SESSION_LOG.md` (commit 1feff48) before any computation; run `runs/2026-11-20_162030_gate_a_demod_indoor` (script `scripts/gate_a_demod.py`, data `data/gdec` seed0/seed1 full-VAE decodes of the stored k = 4 closed loops, 149 frames per trajectory). No mask, filter or threshold was changed after seeing results.

M1: share explained ||A S_low|| / ||O||, median (p10 to p90). Reported regardless of the gate:

| slow_forward | fast_turn | static |
|---|---|---|
| 0.980 (0.966 to 0.984) | 0.996 (0.991 to 1.002) | 0.960 (0.934 to 0.974) |

M2: share of the difference field in each component, median (p10 to p90); shares sum to 1 per frame. Seed = seed0 minus seed1 of the same frame (independent closed loops, not same-history pairs). Flicker = frame to frame on valid pixels, exact reprojection, linear colour.

| trajectory | quantity | S_low | S_high | R |
|---|---|---|---|---|
| slow_forward | seed | 0.411 (0.238 to 0.680) | 0.411 (0.170 to 0.550) | 0.164 (0.096 to 0.274) |
| slow_forward | flicker | 0.134 (0.095 to 0.232) | 0.673 (0.505 to 0.773) | 0.182 (0.106 to 0.348) |
| fast_turn | seed | 0.774 (0.439 to 0.895) | 0.170 (0.060 to 0.479) | 0.033 (0.008 to 0.131) |
| fast_turn | flicker | 0.597 (0.428 to 0.811) | 0.357 (0.166 to 0.518) | 0.036 (0.007 to 0.088) |
| static | seed | 0.369 (0.294 to 0.476) | 0.431 (0.253 to 0.540) | 0.168 (0.137 to 0.310) |
| static | flicker | 0.125 (0.084 to 0.207) | 0.695 (0.545 to 0.758) | 0.170 (0.125 to 0.296) |

Condition 1 holds only on fast_turn (needs both medians >= 0.5 on at least 2 of 3): **fails**.

M3: mean over frames t >= 2, sRGB. Fidelity = LPIPS against the same-seed raw output; flicker on the method's own previous output.

| trajectory | raw flicker | colour TAA 0.4 / 0.2 / 0.1 (flicker, LPIPS) | S_low blend 0.4 / 0.2 / 0.1 (flicker, LPIPS) | dominates TAA |
|---|---|---|---|---|
| slow_forward | 0.0198 | 0.0081, 0.0494 / 0.0046, 0.0876 / 0.0027, 0.1168 | 0.0199, 0.0092 / 0.0204, 0.0202 / 0.0207, 0.0296 | no (0 of 3 points) |
| fast_turn | 0.0269 | 0.0119, 0.0554 / 0.0070, 0.0950 / 0.0040, 0.1276 | 0.0246, 0.0122 / 0.0244, 0.0240 / 0.0244, 0.0322 | no (0 of 3) |
| static | 0.0184 | 0.0080, 0.0296 / 0.0047, 0.0614 / 0.0029, 0.0955 | 0.0171, 0.0032 / 0.0168, 0.0083 / 0.0166, 0.0165 | no (1 of 3: only weight 0.4) |

Condition 2 (at least 2 of 3 trajectories) **fails**. Reading: the S_low blend leaves flicker almost unchanged (it removes 0 to 10% of raw flicker, TAA removes 60 to 85%), because on slow_forward and static about 70% of the flicker is in the high-frequency shading S_high, which the method keeps unfiltered by design; the points are low in LPIPS only because they barely change the image. Only on fast_turn is flicker mostly low-frequency, and even there the blend removes under 10% of it (S_low is partly camera-motion shading that the blend lags).

Limitations: (a) outdoor is not measured: no stored sequence of model outputs exists outdoors, so flicker and M3 there are "not measured" (the stored same-history JPEG pairs were not used; the gate already fails indoors); (b) the seed difference is between two independent closed loops, not same-history pairs, so it includes history divergence; (c) outputs are 8-bit sRGB PNG decodes of k = 4 latents (full VAE), not fp16 raw model output; (d) one asset (Bistro interior), one seed pair. Per the preregistered rule this stops the pivot here.

## G. Salvage run (2026-11-21): kernels, GTAA, accelerated UNet, second model

Gates preregistered in `docs/GATES.md` "Salvage gates" (7ea39d1). Details: `docs/MOVE1_RESULTS.md`, `docs/MOVE2_RESULTS.md`, `kernels/BENCH.md`, `docs/NOVELTY_GTAA.md`.

| # | Claim | Evidence | Status | Strength |
|---|---|---|---|---|
| S1 | CUDA reprojection kernel matches the PyTorch reference: max abs 1.8e-7, mask identical on 894 real Bistro pairs; 7.7x (512) / 9.7x (1080p) faster. | `runs/2026-11-21_032150_kernel_gate` | G-K1 **pass** | strong for correctness; speed ratio compares against a reference that also computes extra outputs |
| S2 | Fused GTAA kernel matches its PyTorch reference to 2.4e-7 (same inputs). | same run | G-K2 **pass** | strong |
| S3 | GTAA (reprojection + validity + 3x3 YCoCg clamp + blend) does NOT reduce flicker as much as plain TAA at the same alpha (interior 0.48 vs 0.84, exterior 0.69 vs 0.84 median reduction) and has no better flicker/fidelity trade-off than choosing another TAA alpha. | `runs/2026-11-21_033521_move1_int_both`, `runs/2026-11-21_035003_move1_ext_both` | G-M1 **fail** both scenes | moderate (one trajectory per scene, one seed pair, 3x3 clamp only). The disocclusion part (b) "passes" only through LPIPS map leakage; pixel error is 0 for both. |
| S4 | Merging the ControlLoRA, channels_last and CUDA graphs speed the UNet stage 1.40x in the pipeline (LPIPS <= 2.1e-5); torch.compile alone gives 0.98x. | `runs/2026-11-21_044427_unet_stage_inpipeline`, `runs/2026-11-21_044839_move1_latency` | G-M2 **pass**, thin margin | moderate: run to run variation about 10%; TensorRT not tried |
| S5 | Full stack (3 steps, fine tuned TAESD, GTAA CUDA, accelerated UNet) runs at 501.6 ms p50 against 2384.4 ms for B0 on the 3070: 4.75x, UNet 68% of the instrumented time. | `runs/2026-11-21_044839_move1_latency` | holds | strong within the run |
| S6 | The Gate A decomposition does not hold on RGB<->X (X -> RGB, per frame): albedo x smooth shading explains 0.78 to 0.81 (not >= 0.90), fine scale shading holds 0.10 to 0.14 of the flicker (not >= 0.5); most flicker is in the residual. | `runs/2026-11-21_053826_gate_a_demod_rgbx` | G-G1 **fails** | moderate (assumed normal convention, no irradiance, 30 steps, one scene; the decomposition assumes the output follows the supplied albedo) |
| S7 | Novelty of GTAA as a paper claim: partial overlap (DAGS, AMD, arXiv 2610.02567, targets temporally stabilised generative rendering with a training free temporal guidance). The algorithm is standard TAA; no paper found that applies it to a G-buffer diffusion renderer. Snippets only, no paper read in full. | `docs/NOVELTY_GTAA.md` | provisional | weak |

Consequence for the paper: GTAA is not a positive method claim (S3). The reusable results are the measurement ones: plain TAA is the best stabiliser tried, the flicker is fine scale shading for FrameDiffuser (Gate A) but not for a free-running per frame model (S6), and the 4.75x systems number (S5).

## H. Closeout run (2026-11-21): TensorRT, CIs, Move 2 with verified inputs, kernel study, rasterizer, DAGS

Gates preregistered in `docs/GATES.md` "Closeout gates" (commit 186ab9d). G-M1 (GTAA) is closed as a negative result and was not retuned.

| # | Claim | Evidence | Status | Strength |
|---|---|---|---|---|
| H1 | G-M2 recomputed with a bootstrap CI over 5 repeated runs: UNet stage speedup of the compile stack vs eager 1.395x [1.379, 1.402]; LPIPS vs eager 2.4e-5. | `docs/lat_repeats_summary.json`, runs `2026-11-21_*_move1_latency_rep{1..5}{A,B,C}` | holds (the thin margin of S4 was one early measurement) | strong (5 repeats within 2%; one trajectory; one GPU) |
| H2 | TensorRT fp16 engines for UNet and ControlNet (merged LoRA): full stack 380.5 ms p50 [379.7, 383.6] = 6.35x vs B0 [6.32, 6.40] (B0 2424.4 ms [2412.5, 2431.2]); TensorRT UNet stage 1.82x vs eager; LPIPS vs fp16 eager max 3.4e-4. G-TRT valid. | same runs, `runs/2026-11-21_134219_trt_unet` | holds (speed number only, by G-TRT) | strong for this GPU and these shapes; engines are GPU specific |
| H3 | The isolated vs in-pipeline UNet timing gap is real: isolated call 91 to 92 ms, synchronised 104.8 ms, inside denoise 133.5 ms, stage timer about 191 ms per step (eager, unmerged). | `runs/2026-11-21_133834_unet_diag` | holds | moderate (one run) |
| H4 | RGB<->X normal convention (from the official model's own prediction, preregistered procedure): n_model = diag(1, -1, -1) n_OpenCV camera, cosine 0.985 vs 0.832 for the next sign pattern. The official code/README do not state it. | `docs/MOVE2_CONVENTIONS.md`, `docs/m2/rgbx_conv_result.json` | holds | strong (2 distinct views plus a third; the same pattern run 1 assumed) |
| H5 | G-G1R (i), corrected normals, no irradiance: **fails with valid inputs** (M1 0.78 to 0.81, S_high share 0.10 to 0.15); reproduces run 1. | `runs/2026-11-21_155952_gate_a_demod_rgbx_c1` | G-G1R (i) fails | moderate (one scene, one prompt, 30 steps) |
| H6 | EXPLORATORY: using the albedo RGB<->X predicts from its own output instead of the supplied base colour raises M1 to 0.83 to 0.91 and moves the flicker out of the residual (R 0.57 -> 0.19 to 0.38) into low-frequency shading S_low (0.46 to 0.66), not fine-scale shading (S_high 0.14 to 0.17). | `runs/2026-11-21_164344_gate_a_demod_rgbx_c1_predalbedo` | exploratory, not a gate | weak (prediction from seed 0 output only, 30 steps; the RGB -> X albedo is itself a model estimate) |
| H7 | fp64 geometry dominates the kernel time (hypothesis of run 1) is CONFIRMED by experiment: fp32 geometry makes `reproject` 4.9x (512) to 6.4x (1080p) faster; coalescing matters only in fp32 (2.7x to 4.0x); the shared memory tile gives nothing; fusion 1.2x. ncu was not usable in WSL2 (ERR_NVGPUCTRPERM), no counter data. | `kernels/NSIGHT.md`, `runs/2026-11-21_141916_kernel_variants`, `runs/2026-11-21_141947_mem_peak_copy` | holds (fallback method) | moderate (event timing only) |
| H8 | The CUDA rasterizer (branch exp/cuda-raster-draft) with near-plane clipping and tangent space normal mapping meets PLAN Phase 1 on 9 or 10 of the 10 views: IoU 10/10, depth 9/10, normals 10/10 (G-R1 pass); development set, 12 other views 12/12, 8/12, 11/12. | `docs/RASTER_DRAFT.md` on that branch, `runs/2026-11-21_142823_raster_vs_blender`, `runs/2026-11-21_142850_raster_vs_blender` | G-R1 pass (development set) | moderate |
| H9 | DAGS (arXiv 2610.02567) read from the arXiv HTML full text: gives the geometry-stable/appearance-flickers argument without measuring it, compares only OIDN and RGB<->X, uses ground truth G-buffers plus a 1-spp frame; no pixel-space accumulation after decoding. Verdict unchanged: partial overlap. | `docs/NOVELTY_GTAA.md` | holds | moderate (PDF text not extracted, HTML read) |
| H5b | G-G1R (ii), corrected normals + Blender irradiance: **fails with valid inputs** (M1 0.75 to 0.79; S_high 0.13 to 0.19); adding irradiance lowers raw flicker (0.12-0.15 -> 0.09-0.11) and does not raise M1. Final Move 2 wording: fails with valid inputs. | `runs/2026-11-21_180657_gate_a_demod_rgbx_c2` | G-G1R (ii) fails | moderate (Blender sun+sky irradiance, constant roughness channel, 30 steps, one scene) |
| H6b | EXPLORATORY albedo gap: M1 with the RGB<->X predicted albedo minus M1 with the supplied one = +0.074 (config i) and +0.106 (config ii); flicker moves from the residual into low frequency shading (S_low 0.31 to 0.66), S_high stays 0.13 to 0.25. | `runs/2026-11-21_164344_...predalbedo`, `runs/2026-11-21_183217_gate_a_demod_rgbx_c2_predalbedo` | exploratory | weak |
