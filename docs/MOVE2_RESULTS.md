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
