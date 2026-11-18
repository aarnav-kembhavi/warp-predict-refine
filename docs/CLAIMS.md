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

| # | Claim | Evidence | Status | Strength |
|---|---|---|---|---|
| C1 | Warp start (begin denoising from the reprojected previous frame) beats from-noise sampling at equal steps. | Gate 3 provisional: `runs/2026-11-12_043738_gate3_bistro_int_slow_forward`, `..._051825_..._fast_turn`, `..._055924_..._static`. B2/B1 LPIPS ratio at N = 4 is 5.6 / 10.2 / 3.7, artefacts on all trajectories. Not fixed by tone matching (LPIPS stays 0.28, `scripts/x_tone_check.py` on `runs/2026-11-16_201814_...`). | **fails** | strong (149 frames × 3, large effect) |
| C2 | Geometry features predict the per-frame step count (oracle k). | Same-history oracle, indoor (Step 2). Oracle k at the only valid threshold (0.5×) is a 3-vs-4 flip: mode 91% / 87% / 78%. No feature reaches \|rho\| ≥ 0.5 with a 95% block-bootstrap CI excluding 0. Largest: fast_turn fraction valid vs R_k3, +0.44 [+0.15, +0.68]. Static has constant features, so all of its variation is model randomness. | **fails indoors** | strong (pre-registered bar, 3 × 149 frames, bootstrap CIs) |
| C2o | The same claim outdoors. | `runs/kaggle/m2-oracle-ext-sf2/runs/2026-11-18_214802_m2_oracle_bistro_ext_slow_forward`. Only 0.5× is valid (FREEZE passes 1× on 42%). Oracle k {2: 10, 3: 48, 4: 89, 6: 2}, mode 60%. Best feature: depth edge density vs R_k3, +0.24 [+0.10, +0.43], below the bar. | **fails outdoors** | moderate (one trajectory: fast_turn and static not rendered) |
| C3 | Few steps from noise are indistinguishable from 10 steps. Indoors R_k3 < 1 on 100% / 100% / 94% of frames (median 0.60 / 0.62 / 0.62) and R_k2 > 1 on most frames (median 1.42 / 1.39 / 1.98). | the three `runs/kaggle/m2-oracle-*` dirs | holds | strong. Prior art: this is the known "few steps suffice" result (AlayaRenderer-Flash, RenderFlow train for it) |
| C4 | Cross-frame warped feature caching (DeepCache-style shallow pass) gives no useful gain. On fast_turn (3070) k4 XFXF is 0.050 at 546 ms vs k3 0.054 at 546 ms. On slow_forward and static (T4) k4 XFXF / FXXF are 0.054 / 0.122 at about 760 ms vs k3 0.076 / 0.136 at 790 ms: slightly better than k3 on both axes, but all differences are below the same-history seed floor, and no variant beats k4. | `runs/2026-11-16_204206_x_lab_xframe2_fast_turn`, `runs/kaggle/lab-xframe/runs/*`, `runs/kaggle/lab-cache/runs/*` | **fails as a contribution** (a gain under 1 seed floor, old ruler) | weak to moderate (old ruler, 50 frames) |
| C5 | A G-buffer guided tiny decoder beats a fine-tuned tiny decoder at 512². The guided decoder reaches val LPIPS 0.0455 vs 0.0431 for the no-G-buffer control (vs the full VAE on the same latent, fast_turn held out). Stock TAESD is 0.0580. | `data/gdec/gdec.pt.json`, control log in `FABLE.md` at commit `e0627d6`; finished control this session: `runs/kaggle/m2-gdec-nog-t025/runs/gdec/gdec_nog.gdec.json` (0.0442) | **fails** (the G-buffer adds nothing) | moderate (open loop, 30 validation frames, one room) |

## D. Decoder results (Step 4)

| # | Claim | Evidence | Status | Strength |
|---|---|---|---|---|
| D1 | Fine-tuned TAESD (no G-buffer) is closer to the full VAE than stock TAESD. Closed loop at k = 3, LPIPS vs the same latent: indoor fast_turn 0.0415 vs 0.0553; outdoor (not trained on) 0.0603 vs 0.0634. Flicker is lower on both. | `runs/kaggle/m2-dec-int/runs/2026-11-18_214940_m2_decoders_bistro_int_kaggle_fast_turn`, `runs/kaggle/m2-dec-ext/runs/2026-11-18_214824_m2_decoders_bistro_ext_kaggle_slow_forward` | holds indoors; marginal outdoors | moderate (one trajectory per scene) |
| D2 | A temporal tiny decoder (warped previous output + validity as input) lies below the full VAE + TAA curve on fidelity vs flicker. | Same runs; `docs/m2/dec_indoor_fast_turn.png`, `docs/m2/dec_outdoor_slow_forward.png`. Every temporal point (lam 0.25, 1, 4) is dominated by the TAA curve on both scenes. Indoors, at flicker 0.0243, TAA has LPIPS ≈ 0.011 vs 0.043. | **fails** (kill criterion of 01:04 met) | moderate (pre-registered; one trajectory per scene; the flicker metric favours TAA, see the SESSION_LOG caveats) |
| D3 | `cond: latent` (reuse the previous final latent as the ControlLoRA condition, no VAE encode) is within 10% on LPIPS and flicker. | Same runs. Holds indoors: VAE flicker 0.0269 vs 0.0274; fine-tuned TAESD LPIPS +6%. Outdoors: fine-tuned TAESD LPIPS +68%, VAE flicker −19%. | **fails** (holds indoors only) | moderate |
| D4 | Speed on the local RTX 3070 (fp16, fast_turn, 129 timed frames). B0 2374.6 ms p50 / 2435.0 ms p99. k3 full VAE 950.4 ms p50: 2.50× (same run). k3 fine-tuned TAESD 655.1 ms p50 / 710.7 ms p99: 1.54× over k3 full VAE (same run). At k = 3 with a tiny decoder the UNet is 75% of the frame and ControlNet 18%. | `runs/2026-11-19_041756_m2_speed_b0check_fast_turn`, `runs/2026-11-19_032344_m2_speed_fast_turn`, `docs/m2/stage_breakdown_3070.png` | holds (B0 to the fastest path, about 3.6×, crosses runs: an estimate only) | strong for within-run ratios |

## E. Speed facts already measured (Phase 0)

| # | Claim | Evidence | Status | Strength |
|---|---|---|---|---|
| E1 | B0 (10 steps, fp16, 3070) runs at 2378 ms p50 and 2460 ms p99. t_fixed is 347 ms, t_step 230 ms, f = 0.131, so 3 steps can be at most 2.55× faster. fp32 does not fit in 8 GB. | `runs/2026-11-11_223117_p0_hillside_sponza_fp16_profile`, `..._225026_..._fp32_profile` | holds | strong for that session. Later sessions measured B0 at 1.3 to 1.4 s per frame, so timings are only compared within one run. |
| E2 | At 4 steps the VAE is about half the frame: k4 with the SD VAE takes 680 ms and k4 with TAESD 605 ms (fast_turn, 3070). | `runs/2026-11-16_203505_x_lab_taesd_fast_turn` | holds | moderate (mean, not the 100-frame p50/p99 protocol) |
