# PAPER_OUTLINE.md: the paper the data supports (2026-11-19)

Every number cited here is in `docs/CLAIMS.md` with its run directory. The outline uses only claims
marked holds or fails there. Section 5 is resolved: Step 4 found that the temporal decoder adds nothing
over TAA (D2 fails), so the paper is an analysis paper.

## Working title

**Measuring an autoregressive G-buffer diffusion renderer: what it uses, how many steps it needs, and
why closed-loop LPIPS misleads.**

Type: an analysis and evaluation paper with negative results. It fits a workshop or a short paper:
- Eurographics or EGSR short papers;
- a CVPR or ICCV workshop on neural rendering or evaluation;
- a TMLR-style venue that values careful negatives.

It is not an A* main-track paper. There is no new method that wins, there are two scenes from one asset
pack, and the model is evaluated outside its training domain.

## Contributions

1. **A same-history measurement protocol** for stochastic autoregressive renderers (`docs/EVAL_PROTOCOL.md`).
   - It uses the seed floor from the same history, the ratio R_k, and sanity baselines (FREEZE and
     BLUR) that every threshold must reject.
   - It uses the same-latent reference for decoder claims, and temporal metrics on geometrically valid
     pixels with the base colour flicker floor.
   - The old ruler (LPIPS against a closed-loop sample, delta 0.126) accepts a frozen frame on a static
     camera (A2, A3).
2. **Characterisation of FrameDiffuser on out-of-domain scenes.**
   - Indoors and outdoors it uses base colour and nothing else above seed noise (B1, B2).
   - Outdoors it reacts to a wrong global depth scale but not to spatial depth structure (B3).
   - The closed loop is stable only with decorrelated noise (B4).
3. **Negative results with their mechanisms.**
   - Warp start fails (C1).
   - Geometry-transported noise is not a flicker fix (B5).
   - Geometry features do not predict the per-frame step count indoors or on slow outdoor motion: oracle
     k is a 3-vs-4 flip that geometry does not explain (C2, C2o slow_forward).
   - **Failed replication (C2o fast_turn):** on one fast outdoor turn (original street view, local GPU render) disocclusion
     and depth edge density predicted the step need (|rho| 0.53 to 0.63), a view-segment effect from one trajectory and one seed.
     Two preregistered replications on new outdoor turns (Kaggle CPU renders, device shown not to matter): fast_turn_b failed on all three
     features (|rho| <= 0.09; a weak test, 32 of 150 frames all sky, features barely moving), and the final attempt C1, chosen to be a valid test
     by preregistered G-buffer criteria (0 all-sky frames, max disocclusion 0.16, std equal to the original's), failed the |rho| >= 0.4 bar with the original's signs
     (+0.21, +0.16, -0.33 at oracle 0.5x; CIs include 0 for two features). Reported as not replicated (CLAIMS: three turns side by side), not a finding. The paper is the analysis paper (section 5b); a small
     "directional only, shrinks on a new street" remark is the most the data support. The question is closed.
   - Cross-frame feature caching gains less than one seed floor (C4).
   - A G-buffer guided tiny decoder gains nothing over a fine-tuned one at 512² (C5).
4. **Decoder and temporal stability.** A learned temporal decoder does not beat plain TAA after the
   full VAE (D2); fine-tuned TAESD is a speed result only (D1, D4); latent reuse does not transfer
   outdoors (D3).

## Sections

1. **Introduction.**
   - Real-time neural rendering from G-buffers. FrameDiffuser runs at about 1 FPS and reports no
     temporal metric.
   - Question: where can a rasterizer's exact geometry help an autoregressive diffusion renderer?
   - Answer: much less than expected, and the standard ruler would have told us otherwise.
2. **Related work.**
   - Diffusion G-buffer renderers: FrameDiffuser, RenderFlow, AlayaRenderer-Flash.
   - Warped noise: How I Warped Your Noise, Go-with-the-Flow, Warped Diffusion, CameraNoise.
   - Caching: DeepCache, WorldCache, ReFrame.
   - Tiny autoencoders: TAESD.
   - Temporal stability metrics: tLPIPS and flicker.
   - Each citation must be checked against its PDF; FABLE.md at `e0627d6` was summary-based.
3. **Setup.**
   - Model: SD 1.5 with ControlNetEx and ControlLoRA; UniPC with 10 steps as B0; fp16; same seed per
     frame.
   - Scenes and trajectories: Bistro interior and exterior (CC BY 4.0), Blender G-buffers, PyTorch
     reference reprojection.
4. **Measurement protocol** (contribution 1).
   - How the ruler fails: A1, A2.
   - Same-history references, R_k, the FREEZE and BLUR validity rule: A3.
   - Temporal metrics and the floor: A4, A5.
5. **Decoder and temporal stability** (version 5b: D2 failed, kill criterion met).
   - Fidelity against the same latent vs flicker on valid pixels (F8), indoors and on the outdoor
     hold-out.
   - Full VAE + TAA dominates every temporal decoder point. The learned history input adds nothing that
     a 10-line exponential blend does not.
   - Discuss the metric: flicker against the warped displayed frame favours TAA. TAA at alpha 0.2 and
     0.1 goes below the base colour flicker floor (ghosting). Only alpha 0.4 stays above it, and it
     alone dominates.
   - Fine-tuned TAESD is kept as a speed result only (D1, D4).
   - `cond: latent` holds indoors and fails outdoors (D3).
6. **Characterisation** (contribution 2): B1, B2, B3, B4.
7. **What does not work, and why** (contribution 3): C1, B5, C2 (and C2o), C4, C5; C3 as the context
   for C2.
8. **Limitations.**
   - Out of the model's training domain; the FrameDiffuser training data was not found.
   - One asset pack, two scenes, three trajectories, one seed for the main runs.
   - Blender G-buffers, not the course rasterizer.
   - The old-ruler parts (B4, B5, C4) are 50 frames.
   - Only slow_forward was rendered outdoors.
9. **Conclusion.**

## Figures and tables, mapped to runs

| # | Figure / table | Source run(s) | Exists? |
|---|---|---|---|
| F1 | Pipeline diagram: rasterizer → G-buffer → FrameDiffuser closed loop → decoder (+ history) | none (drawn) | no |
| F2 | The ruler failing: FREEZE and BLUR R distributions vs thresholds, per trajectory | `runs/kaggle/m2-oracle-*/runs/*/frames.csv` | partly: `docs/m2/rk_indoor.png` has the FREEZE and BLUR medians |
| F3 | R_k box plots, k ∈ {1, 2, 3, 4, 6, 8}, indoor (+ outdoor) | same, plus `runs/kaggle/m2-oracle-ext-sf2/...` | yes (`docs/m2/rk_indoor.png`, `docs/m2/rk_outdoor.png` with slow_forward and fast_turn) |
| F4 | Oracle-k histograms at 0.5×, and feature-vs-R_k3 Spearman with 95% CIs (forest plot) | `analysis.json` of the oracle runs | forest plots yes (`docs/m2/forest_indoor.png`, static omitted for constant features; `docs/m2/forest_outdoor.png`); histograms no |
| T1 | Input sensitivity, indoor and outdoor, as a ratio to the seed difference | `runs/2026-11-12_073025_...`, `runs/2026-11-19_005728_...` | tables exist in `docs/GATES.md` and `docs/SESSION_LOG.md` |
| F5 | Outdoor contact sheet | `runs/2026-11-12_043359_p0_downtownwest_bistro_ext_gate0` | yes (`docs/m2/ext_contact_6.jpg`) |
| F6 | Warp start failure: contact sheet and LPIPS vs steps | Gate 3 runs | yes (`docs/gate3/gate3_contact.jpg`, `gate3_lpips_vs_steps.png`) |
| F7 | Noise correlation vs stability: flicker and LPIPS vs alpha, by trajectory | `runs/kaggle/lab-noise/runs/*` | no (data exists) |
| T2 | Feature caching table (LPIPS and time within one GPU) | `runs/kaggle/lab-xframe/runs/*`, `runs/kaggle/lab-cache/runs/*`, `runs/2026-11-16_204206_...` | no (data exists) |
| F8 | Fidelity vs flicker: full VAE + TAA curve, temporal decoder curve, TAESD, fine-tuned TAESD, flicker floor | `runs/kaggle/m2-dec-int/runs/2026-11-18_214940_...`, `runs/kaggle/m2-dec-ext/runs/2026-11-18_214824_...` | yes (`docs/m2/dec_indoor_fast_turn.png`, `docs/m2/dec_outdoor_slow_forward.png`) |
| F9 | Stage breakdown bars, B0 vs fastest path (3070) | `runs/2026-11-19_032344_m2_speed_fast_turn`, B0 from `runs/2026-11-19_041756_m2_speed_b0check_fast_turn` | partly: `docs/m2/stage_breakdown_3070.png` shows the slowed B0 of the first run; redraw with the re-checked B0 |
| F10 | Video or frame strip: B0 vs TAA vs temporal decoder on fast_turn | `frames/` of the decoder runs (frames 30, 90, 140 per variant) | frames exist; strip not assembled |

## What a stronger version would need (not in scope tonight)

- A scene in the model's training domain, or the FrameDiffuser authors' data.
- A second asset pack, with at least one held-out scene for any decoder claim.
- Several seeds for the main oracle runs.
- The course rasterizer producing the G-buffers (Track G), which also closes the course deliverables.

---

# Closeout status of the paper (2026-11-21): which sections are final, and the source run of every figure and table

Added after the Salvage and Closeout runs (CLAIMS sections G and H). The paper type is unchanged: an analysis and measurement paper with negative results; the systems result (stage breakdown, 6.35x with TensorRT) is a supporting contribution, not the headline. GTAA is a negative result and must not be written as a method.

## Section status

| Section | Status | Notes |
|---|---|---|
| 1 Introduction | pending (text) | content is settled; write after the contributions list is frozen |
| 2 Related work | **pending** | DAGS read (HTML full text, `docs/NOVELTY_GTAA.md`); AlayaRenderer-Flash, RGBX-Next, Frozen History, RenderFlow, DiffusionRenderer not read in full: do not cite specifics from snippets |
| 3 Setup | results final | model, scenes, protocol, seeds; add TensorRT/compile stack description (CLAIMS H2) |
| 4 Measurement protocol | results final | EVAL_PROTOCOL.md, A1 to A5 |
| 5 Decoder, TAA and stability | results final | D1 to D4; GTAA (CLAIMS S3) as the negative result that plain TAA is not improved by a geometry-aware clamp |
| 6 Characterisation | results final | B1 to B4 |
| 7 What does not work | results final | C1 to C5, GTAA (S3), Gate A (F) |
| 7b Where the flicker lives (Gate A) and the second model | **results final for what was measured; wording depends on the Move 2 rerun** | FrameDiffuser: fine-scale shading holds 60 to 70% of the flicker; RGB<->X: CLAIMS S6, H5, H6 (does not hold, a different structure); final wording from `docs/MOVE2_RESULTS.md` |
| 8 Systems (speed) | results final | stage breakdown, 4.74x compile stack and 6.35x TensorRT stack with CIs (H1, H2), kernels (S1, S2, H7) |
| 9 Limitations | pending (text) | one asset pack, two scenes, one seed pair, 3x3 clamp only, no ncu counters, engines GPU specific, second model checked on one scene |
| 10 Conclusion | pending (text) | |

## Figures and tables with source run IDs (new or changed since the previous outline)

| # | Figure / table | Source run(s) | Exists? |
|---|---|---|---|
| F9' | Stage breakdown bars: B0, 3 steps + TAESD-ft, + TAA, + GTAA, full stack compile, full stack TensorRT | `docs/lat_repeats_summary.json`; instrumented stage medians in `runs/2026-11-21_*_move1_latency_rep*` and `runs/2026-11-21_044839_move1_latency` | numbers yes; plot not drawn (redraw from the repeat runs; the old `docs/m2/stage_breakdown_3070.png` is B0 of an older run) |
| T3 | Speed table with bootstrap CI (B0, k3+ft, compile stack, TensorRT stack; UNet stage speedups) | `docs/lat_repeats_summary.json` | table in `docs/MOVE1_RESULTS.md` section 7 |
| T4 | GTAA vs plain TAA per scene (flicker reduction, q ratio, validity region error) and G-M1 verdict | `runs/2026-11-21_033521_move1_int_both`, `runs/2026-11-21_035003_move1_ext_both` (`gm1.json`) | table in `docs/MOVE1_RESULTS.md` section 2 |
| F11 | Flicker / fidelity curve: plain TAA alpha 0.1/0.2/0.4 vs GTAA alpha 0.1/0.2/0.4, both scenes | same runs, `summary.json` medians | not drawn (numbers in MOVE1_RESULTS section 2) |
| T5 | Kernel table: correctness (894 pairs), p50/p95 at 512 and 1080p, variants (fp32/fp64, coalescing, shared memory, fusion) | `runs/2026-11-21_032150_kernel_gate`, `runs/2026-11-21_141916_kernel_variants`, `runs/2026-11-21_141947_mem_peak_copy` | tables in `kernels/BENCH.md`, `kernels/NSIGHT.md` |
| T6 | Gate A decomposition, FrameDiffuser vs RGB<->X (run 1, config i, config ii, predicted albedo) | `runs/2026-11-20_162030_gate_a_demod_indoor`, `runs/2026-11-21_053826_gate_a_demod_rgbx`, `runs/2026-11-21_155952_gate_a_demod_rgbx_c1`, config (ii) and predicted-albedo runs listed in `docs/MOVE2_RESULTS.md` | tables in CLAIMS F and MOVE2_RESULTS |
| F12 | Rasterizer vs Blender, 10 views (IoU, depth, normals) per version | `runs/2026-11-21_054701_...`, `..._142403_...`, `..._142628_...`, `..._142823_raster_vs_blender` | table in `docs/RASTER_DRAFT.md` (branch exp/cuda-raster-draft); only as course material, not as a paper result |
| F13 | RGB<->X render sample: base colour, two seeds (flicker source) | `runs/kaggle/m2-rgbx-fast_turn`, `runs/kaggle/cl-c1-fast_turn` | image strip not assembled |
