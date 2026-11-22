# MOVE2_RESULTS.md: does the Gate A finding hold on a second G-buffer diffusion renderer? (Salvage run, 2026-11-21)

**G-G1: FAILS.** Neither condition holds on any of the three trajectories. Preregistered in `docs/GATES.md` (commit 7ea39d1); aggregation fixed in `docs/SESSION_LOG.md` ("Move 2 pre-run decisions", commit b945be6) before any Gate A number existed for this model.
The definitions are `scripts/gate_a_demod.py`, unchanged except for the data root and run name (env `GATEA_ROOT`, `GATEA_NAME`).

## Second model

RGB<->X, X -> RGB direction (Zeng et al., SIGGRAPH 2024), weights `zheng95z/x-to-rgb`, Stable Diffusion based, per frame (no history, no autoregression).
Feasibility (5a), checked by reading the HF LICENSE file and the repository code: licence is the Adobe Research License (noncommercial research only; fine here); weights public; README recommends 12 GB, fp16 at 512x512 ran on a Kaggle T4;
inputs albedo, normal, roughness, metallic, irradiance (a missing channel becomes zero latents). We supply all but irradiance. Not tried: DiffusionRenderer (a video diffusion model that takes whole clips) and AlayaRenderer (a Wan 2.1 video DiT; reported on an H200). VRAM on a T4 was not measured for either; RGB<->X was usable first, as the brief orders.
Setup and the unverified conventions are in the SESSION_LOG entry: DDIM 30 steps (demo default 50), guidance 7.5 / 1.5, 512x512, per frame seed `frame_seed(s, t)` for s = 0, 1 (independent noise every frame, so flicker here is independent sampling). Camera space normal convention (x right, y up, z toward the viewer) is **assumed**, not verified; irradiance omitted.
Renders: Kaggle T4, kernels `m2-rgbx-{fast_turn,slow_forward,static}` (accounts 1, 2, 3), outputs in `runs/kaggle/m2-rgbx-*`, copied to `data/rgbx/<traj>/seed{0,1}_img` (150 frames each). Spot check image (interior fast_turn frame 40, seed 0 and seed 1 next to the base colour): a coherent, plausible interior; the two seeds differ visibly in lighting (lamp glow, window brightness).

## Gate A decomposition on the RGB<->X output (run `runs/2026-11-21_053826_gate_a_demod_rgbx`, same Bistro interior frames and G-buffers as the FrameDiffuser Gate A)

Medians over frames (flicker over 149 frames, exact reprojection, valid pixels, linear colour; shares sum to 1 per frame):

| trajectory | M1: share explained by albedo x smooth shading (median, p10 to p90) | flicker share in S_low | S_high (fine scale shading) | R (residual) |
|---|---|---|---|---|
| slow_forward | 0.809 (0.743 to 0.856) | 0.335 | **0.097** | 0.564 |
| fast_turn | 0.809 (0.733 to 0.879) | 0.319 | **0.101** | 0.575 |
| static | 0.780 (0.744 to 0.824) | 0.273 | **0.144** | 0.577 |

Seed difference shares (seed 0 minus seed 1, independent renders): S_low 0.28 to 0.31, S_high 0.12 to 0.15, R 0.56 to 0.58 on all three.

| G-G1 condition | threshold | result (trajectories passing, of 3) |
|---|---|---|
| albedo x smooth shading share | >= 0.90 | 0.78 to 0.81: **0 of 3** |
| fine scale shading share of flicker | >= 0.50 | 0.10 to 0.14: **0 of 3** |
| **G-G1** | | **FAILS** (neither holds) |

## Reading

The FrameDiffuser finding does **not** carry over to this model as stated. In FrameDiffuser's outputs 96 to 99% of the image was albedo x smooth shading and 60 to 70% of the flicker sat in fine scale shading. For RGB<->X the same decomposition explains only about 80% of the image,
and the majority of both the seed difference and the flicker (56 to 58%) lies in the residual R, i.e. in colour and brightness changes that are not albedo times shading of the supplied base colour. The flicker is also much larger (raw flicker 0.118 to 0.151 against 0.018 to 0.027 for FrameDiffuser; taken from the same script, `runs/2026-11-21_053826_gate_a_demod_rgbx` M3 `raw`), as expected from independent per frame sampling with no history.
Plain TAA at alpha 0.4 still removes most of it (flicker 0.041 to 0.049 for the three trajectories, LPIPS to the raw frame 0.14 to 0.15), the same ordering as before, but this is not what G-G1 tests.

What this does and does not show:
- It does not show that the albedo/shading story is wrong for FrameDiffuser; it shows the decomposition is not a property of G-buffer diffusion renderers in general. RGB<->X does not stay close to the supplied albedo, probably because it is not trained to (it re-lights and re-colours freely), and we did not give it irradiance.
- The pre-registered G-G1 is a statement about the Gate A decomposition (albedo = base colour, a guided-filter smooth shading). A model that moves away from the supplied albedo fails M1 by construction. We did not test an alternative decomposition and may not (rule: no swapping metrics).
- Threats to validity: normal convention assumed; irradiance omitted; 30 steps instead of 50; one prompt; one scene (Bistro interior, all three trajectories); the model is an indoor model; only the X -> RGB direction; fp16 on a T4. A different normal convention could change how well the output follows the geometry, not the decomposition's meaning.

---

# Closeout rerun with verified inputs (2026-11-21)

Gates: G-G1R in `docs/GATES.md` "Closeout gates" (identical thresholds and aggregation to G-G1; only the inputs are corrected). Conventions from the official code: `docs/MOVE2_CONVENTIONS.md`.
Reuse of run 1 above is unchanged; run 1 stays valid as what it measured.

## What was wrong with the inputs, and what was not

- **Normals: not wrong.** The official repository never states the normal axes (only the prompt "Camera-space Normal"), so the axes were determined by the preregistered procedure: the official RGB -> X model's own normal prediction on our lit frames, compared with our camera space normals under all eight sign patterns (`docs/m2/rgbx_conv_result.json`, Kaggle kernel `wpr-cl-conv`).
  Result: n_model = diag(1, -1, -1) n_OpenCV, median cosine 0.985 (0.972 on the third view), next best 0.832, accepted by the preregistered rule. This is exactly what run 1 had assumed. So the "assumed normal convention" confound named after run 1 is removed, and it was not a cause of the failure.
- **Albedo, roughness, metallic:** consistent with the official loaders already (linear albedo, [0, 1] roughness and metallic). Data fact found while checking channel statistics (`runs/2026-11-21_154306_rgbx_input_stats`, interior fast_turn frame 40): the roughness buffer of our packs is constant (0.741) on all covered pixels, so the roughness channel carries no information in any of our runs, run 1 included.
- **Irradiance:** run 1 left it out (zero latents). Closeout config (ii) supplies it: Cycles CPU render, diffuse direct + diffuse indirect light passes (colour excluded), 16 spp, OIDN denoised, same scene, lighting and cameras as the pack (`scripts/blender_irradiance.py`, Kaggle CPU kernels `wpr-cl-irr-*`, 450 frames), passed through the official EXR loader (`tonemapping=True, clamp=True`: exposure normalised to a 0.18 log-mean luminance, then clamped; after the loader the frame 40 channels have mean 0.72 / 0.66 / 0.52, max 1.0). The Blender lighting is a sun plus a sky: it is not FrameDiffuser's lighting and not "the truth" for this scene; it is a physically consistent diffuse lighting input.

## G-G1R (i): corrected normals, no irradiance: **fails with valid inputs**

Run `runs/2026-11-21_155952_gate_a_demod_rgbx_c1` (Kaggle T4 renders `runs/kaggle/cl-c1-*`, 150 frames x 2 seeds x 3 trajectories, DDIM 30 steps, same seeds as run 1; the decomposition is `scripts/gate_a_demod.py` unchanged).

| trajectory | M1 (albedo x smooth shading share) | flicker share S_high (fine scale) | S_low | R |
|---|---|---|---|---|
| slow_forward | 0.809 | 0.098 | 0.337 | 0.562 |
| fast_turn | 0.809 | 0.101 | 0.317 | 0.573 |
| static | 0.779 | 0.145 | 0.272 | 0.577 |

M1 >= 0.90 on 0 of 3, S_high >= 0.50 on 0 of 3: **fails**. The numbers reproduce run 1 to the third decimal (run 1: 0.809 / 0.809 / 0.780 and 0.097 / 0.101 / 0.144), which also shows that the Kaggle renders are reproducible (same seeds, same inputs).

## G-G1R (ii): corrected normals + irradiance: **fails with valid inputs**

Renders: local RTX 3070 (the Kaggle kernels `wpr-cl-c2-*` stayed in the queue for hours; the identical script `scripts/rgbx_render2.py` was run locally, same seeds, same 30 steps), `runs/rgbx_c2_local/<traj>/seed{0,1}_img`; decomposition `runs/2026-11-21_180657_gate_a_demod_rgbx_c2`.
Irradiance is the Blender diffuse light pass through the official EXR loader (above). Frame 40 visual check (config i, ii seed 0, ii seed 1, base colour): the renders look like plausible lit versions of the scene; irradiance visibly changes the lighting; the windows, where the base colour is black, are filled with different invented outdoor content per seed.

| trajectory | M1 | flicker share S_high | S_low | R | raw flicker |
|---|---|---|---|---|---|
| slow_forward | 0.768 | 0.145 | 0.130 | 0.714 | 0.0919 |
| fast_turn | 0.788 | 0.129 | 0.180 | 0.685 | 0.0919 |
| static | 0.749 | 0.186 | 0.128 | 0.681 | 0.1064 |

M1 >= 0.90 on 0 of 3, S_high >= 0.50 on 0 of 3: **fails**. With irradiance the raw flicker drops (0.12 to 0.15 -> 0.09 to 0.11) and the albedo x smooth shading share goes slightly DOWN (0.78 to 0.81 -> 0.75 to 0.79): the extra input makes the model move further from the supplied albedo, not closer.

## EXPLORATORY (not a gate): decomposition with the albedo RGB<->X predicts from its own output

Same decomposition code, base colour replaced by the albedo that the official RGB -> X model predicts from the seed 0 output of each frame (30 steps; linear = png ** 2.2). Runs `runs/2026-11-21_164344_gate_a_demod_rgbx_c1_predalbedo` (i), `runs/2026-11-21_183217_gate_a_demod_rgbx_c2_predalbedo` (ii).

| config / trajectory | M1 supplied -> predicted albedo | S_high flicker share | S_low | R |
|---|---|---|---|---|
| (i) slow_forward | 0.809 -> 0.879 | 0.098 -> 0.143 | 0.337 -> 0.568 | 0.562 -> 0.278 |
| (i) fast_turn | 0.809 -> 0.910 | 0.101 -> 0.174 | 0.317 -> 0.655 | 0.573 -> 0.194 |
| (i) static | 0.779 -> 0.829 | 0.145 -> 0.164 | 0.272 -> 0.456 | 0.577 -> 0.379 |
| (ii) slow_forward | 0.768 -> 0.892 | 0.145 -> 0.245 | 0.130 -> 0.370 | 0.714 -> 0.380 |
| (ii) fast_turn | 0.788 -> 0.911 | 0.129 -> 0.234 | 0.180 -> 0.496 | 0.685 -> 0.248 |
| (ii) static | 0.749 -> 0.820 | 0.186 -> 0.212 | 0.128 -> 0.308 | 0.681 -> 0.472 |

**Albedo gap (mean over the three trajectories, M1 predicted minus M1 supplied): +0.074 (config i), +0.106 (config ii).** Reading: part of the "not albedo x shading" share is the model drifting away from the supplied base colour (the assumption of the decomposition): with its own albedo M1 reaches 0.82 to 0.91 and the residual R share of the flicker drops from 0.56 to 0.71 to 0.19 to 0.47.
But the flicker that leaves the residual lands in LOW frequency shading (S_low 0.31 to 0.66), not in fine scale shading (S_high 0.13 to 0.25, always below 0.5). So even with the benefit of the doubt on the albedo, the FrameDiffuser pattern (60 to 70% of the flicker in fine scale shading) is not found in RGB<->X. Caveats: the predicted albedo is itself a model estimate from the same output (it can absorb part of the shading, which would inflate M1), it comes from the seed 0 frame and is used for both seeds, and the prediction ran for 30 steps with one seed.

## Final wording for Move 2

**Fails with valid inputs** (G-G1R (i) and (ii)): with the normal convention determined from the official model and with irradiance supplied, the Gate A decomposition on RGB<->X outputs gives M1 0.75 to 0.81 (needs 0.90) and fine scale shading holds 0.10 to 0.19 of the flicker (needs 0.50) on all three Bistro interior trajectories. The finding "the flicker lives in fine scale shading the model regenerates" is a property of FrameDiffuser (or of autoregressive/history conditioned renderers), not shown to hold for a per frame renderer such as RGB<->X, where most of the flicker is in the residual (colour and content that does not follow the supplied albedo, including invented content behind windows) and, once its own albedo is used, in low frequency shading.
What remains unverified: other scenes and prompts; the outdoor model; 50 steps instead of 30; irradiance in its training distribution (we give Blender sun and sky diffuse light, not photographs); a roughness channel that is constant in our packs.
