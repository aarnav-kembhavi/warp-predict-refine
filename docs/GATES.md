# GATES.md

Evidence and the human's decision for each gate. Claude Code presents evidence; the human decides.

## Gate 0

Status: **evidence complete, waiting for the human's decision.**

### Summary against the gate criteria

| Criterion | Result | Verdict by the plan's rule |
|---|---|---|
| Runs within 8 GB | fp16: 4950 MB reserved. fp32: 8266 MB, spills to shared memory | fp16 passes |
| Seconds per frame | fp16: 2.38 s median, 2.46 s p99 (10 steps) | (reported) |
| `f = t_fixed / (t_fixed + 10 t_step)` | fp16: **0.131** | **pass** (<= 0.35) |
| Seed noise floor (LPIPS) | 0.107 closed loop; 0.063 same previous frame | (reported; choose `delta`, see below) |
| 0C: own G-buffers through Hillside | coherent interior across 30 frames once the depth scale is fixed | **human call**, see `docs/img/gate0_frames.png` |

Setup for every run below: Hillside weights, Stable Diffusion 1.5 base, UniPC scheduler, 10 steps,
guidance 1.0, 512x512. The input is the Blender Sponza sequence `data/gbuffers/raw/sponza_nave_slow_forward_60`
with the convention fixed in 0C (`depth_far = 400 m`). RTX 3070 Laptop GPU 8 GB, WSL2, on AC power,
"Legion Performance Mode" power plan.

### 0B: cost of the baseline

fp16, run `runs/2026-11-11_223117_p0_hillside_sponza_fp16_profile`, 20 warm up frames discarded,
200 timed frames, closed loop:

| | median | p99 |
|---|---|---|
| Frame time, uninstrumented | 2378 ms | 2460 ms |
| Frame time, synchronised per stage | 2655 ms | 2732 ms |

Per stage (median ms per frame; the three step stages are summed over 10 steps):

| Stage | ms / frame | per step |
|---|---|---|
| G-buffer prep (on GPU) | 1.3 | |
| VAE encode, previous frame | 110.6 | |
| Noise init | 0.2 | |
| ControlNet | 440.3 | 44.0 |
| UNet | 1829.1 | 182.9 |
| Scheduler | 28.5 | 2.9 |
| VAE decode | 234.7 | |

- `t_fixed` = **347 ms**, `t_step` = **230 ms**, so **`f` = 0.131** (threshold: pass at <= 0.35).
- Speedup ceiling at 3 steps, `(t_fixed + 10 t_step) / (t_fixed + 3 t_step)`: **2.55x**.
- Peak VRAM: 4575 MB allocated, 4950 MB reserved by torch. It fits in 8 GB.
- GPU temperature 52 °C at the start, 66 °C at the end.
- The stage times add up to 2646 ms against 2655 ms measured per frame, so the breakdown accounts for the whole frame.
- The synchronised pass is about 280 ms slower than the uninstrumented one. That gap is the cost of the extra synchronisations, so stage numbers slightly overstate the time of an unsynchronised pipeline.

fp32, run `runs/2026-11-11_225026_p0_hillside_sponza_fp32_profile`, same protocol:

| | fp16 median | fp32 median | fp32 p99 |
|---|---|---|---|
| Frame, uninstrumented | 2378 ms | 4572 ms | 6346 ms |
| ControlNet per step | 44.0 | 94.3 | |
| UNet per step | 182.9 | 329.1 | |
| VAE encode | 110.6 | 131.3 | 959.0 |
| VAE decode | 234.7 | 2080.5 | 3040.4 |
| `t_fixed` / `t_step` | 347 / 230 | 2213 / 426 | |
| `f` | 0.131 | 0.342 | |
| Peak VRAM reserved | 4950 MB | **8266 MB** | |

- fp32 reserves more than the card's 8192 MB. Under WSL2 the driver falls back to shared system memory instead of failing. Our interpretation, not measured directly: that spill is why fp32 VAE decode is about 9x slower than fp16 and why its p99 is so spread.
- The GPU went from 60 °C to 84 °C during the fp32 run, so the fp32 numbers are probably also affected by throttling.
- **fp16 is the only usable precision on this laptop.** All later phases use fp16. fp32 "fits within 8 GB" only because of the spill, so for the gate's "runs within 8 GB" criterion we treat it as not fitting.

### 0B: seed noise floor

Run `runs/2026-11-11_233330_p0_hillside_sponza_fp16_noise_floor`, fp16, 50 frames, seeds 0 and 1,
LPIPS with the AlexNet backbone.

| Comparison | LPIPS mean | median | p10 to p90 | PSNR mean |
|---|---|---|---|---|
| **Closed loop**: run A and run B each follow their own outputs (what PLAN.md 0B specifies) | **0.107** | 0.105 | 0.095 to 0.123 | 21.49 dB |
| **Same previous frame**: run C uses seed 1 but is conditioned on A's previous outputs | **0.063** | 0.057 | 0.049 to 0.082 | 25.42 dB |
| Same seed repeated (determinism check) | 0.000 | | | identical |

- The pipeline is deterministic for a fixed seed: max absolute pixel difference 0.
- The closed loop difference does not grow over 50 frames: mean LPIPS 0.114 over the first 10 frames, 0.111 over the last 10.
- **Decision needed: which floor defines `delta`.** PLAN.md says `delta = 2 x seed noise floor LPIPS`.
  - Plan's literal definition (closed loop): `delta = 0.214`.
  - Alternative (same previous frame): `delta = 0.126`. Our recommendation. The Phase 4 oracle compares step counts that all start from the same warped frame, which is the same-input situation. The closed loop number also includes the two runs drifting apart through their different histories.
  - Either way the value must be fixed before any Phase 3 result is looked at (rule 9).

### 0C: own G-buffers through the pretrained model

Viewing run `runs/2026-11-11_234150_p0_hillside_sponza_fp16_gate0`, 30 frames, slow forward walk down
the Sponza nave, seed 0. Evidence image **`docs/img/gate0_frames.png`** shows frames 0, 6, 12, 17, 23 and 29.
Rows from top to bottom:
1. FrameDiffuser output.
2. Our base colour input.
3. Exposure matched Cycles render. This is a stand-in for the ground truth frame 0, not a target.

What Claude Code observes (for the human to check, not a verdict):
- The scene layout is kept in every frame: arcades, banners, the floor, the far wall with its crest.
- Lighting is a warm interior style consistent with the Hillside training prompt ("apartment at night, lamps"). It looks nothing like the Cycles daylight render, which is expected for an environment specific model.
- Frame to frame the output is stable. There is no visible drift over 30 frames, and the seed difference does not grow over 50 frames (closed loop LPIPS 0.114 over the first 10 frames, 0.111 over the last 10).
- Weak points: banner fabric shows banding and moiré patterns, and colours are posterised in places.
- How it got here: with the first guess at the depth convention (30 m), output was badly smeared and blurry (`runs/2026-11-11_191010_p0_hillside_sponza_fp16_default`). The 0C sweep traced this to depth scale alone. A constant white depth works as well as the best scale, so the depth channel adds almost no signal at indoor distances.

Convention details: `docs/CONVENTIONS.md`, questions 1 to 3.

### Risks to carry forward

1. **Depth carries no usable signal.** The model essentially ignores depth at this scale. That does not hurt the project: our reprojection uses the float depth buffer, not this channel. But it should be stated in the report.
2. **Frame 0 needs a lit image.** We use a Cycles render; FrameDiffuser expects a ground truth frame. This is a fixed setup choice for all methods, so comparisons stay fair.
3. **Amdahl ceiling.** With `f = 0.131`, going from 10 to 3 steps gives at most 2.55x (fp16). The fixed cost is split between VAE decode (235 ms) and VAE encode (111 ms); these are the Phase 6 levers.
4. **Laptop thermals.** The GPU reached 84 °C during the fp32 run. Phase 6 timings need the cool down protocol.

### Decisions needed from the human

1. **Gate 0: pass or not.** The 0B numbers pass. 0C depends on your judgement of `docs/img/gate0_frames.png`: plausible or garbage?
2. **`delta` for Gates 3 and 4: 0.126 (2 x the same-previous-frame floor, recommended) or 0.214 (2 x the closed loop floor, the plan's literal wording).** It has to be fixed before Phase 3 results are seen.
3. Optional: whether Phase 1 keeps Sponza, given its Crytek licence (see `docs/CONVENTIONS.md`, Assets).

### Decision

**Recorded 2026-11-12 (human, after reviewing the evidence above):**

1. **Quality threshold.** `delta = 0.126` (2 x the same-previous-frame seed floor) is primary. Every result is also reported at `delta = 0.063` (1 x that floor). Raw LPIPS is stored for every frame and every setting, so thresholds can change later without rerunning.
2. **Seeds.** Every method uses the same noise seed for a given frame (`frame_seed(seed, frame_index)` in `src/wpr/diffusion/sequence.py`). No exceptions.
3. **Precision.** fp16 everywhere from now on.
4. **Gate 0 is NOT signed yet.** It waits on:
   - Part 2: the input sensitivity check (which G-buffer inputs the model actually uses on our scene).
   - Part 3: replacing Crytek Sponza with assets whose licence clearly allows publishing renders, then rerunning the 0C check and regenerating the evidence image.

Phase 1 does not start until Gate 0 is signed.

## Gate 3 (PROVISIONAL preview, overnight 2026-11-12; NOT a gate decision)

Status: **provisional evidence only.** It was run ahead of Gate 0 being signed and before Phases 1 and 2
(it uses the Blender pack and the PyTorch reference reprojection). Thresholds were fixed before the runs:
`delta = 0.126` (primary) and `0.063` (strict).

Setup: Bistro interior pack (INTERFACES v1), slow_forward / fast_turn / static, 150 frames each. Hillside
weights, fp16, one shared seed per frame, every method closed loop, frame 0 shared. B2 uses pixel space
warp and aligned conditioning (`src/wpr/diffusion/warp_start.py`). Fidelity is LPIPS (AlexNet) against
B0 for the same frame and seed. Runs:
- `runs/2026-11-12_043738_gate3_bistro_int_slow_forward`
- `runs/2026-11-12_051825_gate3_bistro_int_fast_turn`
- `runs/2026-11-12_055924_gate3_bistro_int_static`

Tables, plots and contact sheet are in `docs/gate3/` (`gate3_table.md`, `gate3_equal_steps.md`, `gate3_lpips_vs_steps.png`, `gate3_lpips_vs_time.png`, `gate3_contact.jpg`).

Sanity checks before the runs passed (`runs/2026-11-12_041541_warp_start_checks`):
- N = 10 through the warp path is bit identical to B0.
- A mid schedule restart reproduces the uninterrupted run (LPIPS at most 3.4e-4).
- Static, N = 2, single step from a fixed previous frame: output stays within LPIPS 0.021 of it.

### Equal steps, mean LPIPS against B0 (fraction of frames within 0.126 / 0.063)

| Trajectory | k = N | B1 from noise | B2 warp start | B2 / B1 |
|---|---|---|---|---|
| slow_forward | 2 | 0.132 (0.15 / 0.00) | 0.419 (0.00 / 0.00) | 3.2 |
| slow_forward | 4 | **0.053 (1.00 / 0.93)** | 0.296 (0.00 / 0.00) | 5.6 |
| slow_forward | 8 | 0.018 (1.00 / 1.00) | 0.200 (0.00 / 0.00) | 11.1 |
| fast_turn | 2 | 0.117 (0.72 / 0.00) | 0.402 (0.00 / 0.00) | 3.4 |
| fast_turn | 4 | **0.029 (1.00 / 1.00)** | 0.296 (0.00 / 0.00) | 10.2 |
| fast_turn | 8 | 0.002 (1.00 / 1.00) | 0.215 (0.00 / 0.00) | 101.7 |
| static | 2 | 0.227 (0.02 / 0.01) | 0.600 (0.03 / 0.01) | 2.6 |
| static | 4 | 0.149 (0.16 / 0.05) | 0.553 (0.03 / 0.01) | 3.7 |
| static | 8 | 0.108 (0.67 / 0.12) | 0.426 (0.03 / 0.01) | 4.0 |

N = 6 rows and the full metric set (PSNR, SSIM, valid / invalid split, flicker, timings) are in `docs/gate3/gate3_table.md`.

N = 4 ablations, mean LPIPS against B0:

| Trajectory | B2 aligned (pixel) | B2 unaligned (pixel) | B2 aligned latent warp |
|---|---|---|---|
| slow_forward | 0.296 | 0.095 | 0.670 |
| fast_turn | 0.296 | 0.065 | 0.571 |
| static | 0.553 | 0.557 | 0.415 |

Flicker (L1 against the geometry warped previous output, valid pixels), B0 against B2 N = 4:
slow_forward 0.0222 against 0.0192, fast_turn 0.0295 against 0.0132, static 0.0215 against 0.0185.

Median frame time (indicative, not the full protocol):
- B0 about 2.42 s.
- k = N = 2 / 4 / 6 / 8: B1 0.76 / 1.18 / 1.59 / 2.01 s; B2 0.77 / 1.19 / 1.60 / 2.02 s.
- The warp path costs about 10 ms more than from noise at equal steps.

### Against the PLAN.md Gate 3 rules

- **Pass** needs B2 median LPIPS at N = 4 to be at most half of B1 k = 4. Measured ratios: 5.7 (slow_forward), 9.3 (fast_turn), 3.9 (static). **Not met on any trajectory.**
- **Fail type 1** ("from-noise few step is already within delta"): **met on 2 of 3 trajectories.**
  - B1 k = 4 is within 0.126 on 100% of frames for slow_forward and fast_turn, and within 0.063 on 93% and 100%.
  - Its mean LPIPS (0.053 and 0.029) is below the closed loop seed noise floor measured in Phase 0 (0.107). By rule 2 of TEAM_PLAN.md Section 5 it is therefore indistinguishable from B0.
  - On static, B1 k = 4 is not within delta (0.149, 16% of frames).
- **Fail type 2** ("warp start at low N shows artifacts or drift on every trajectory"): **also met.** The contact sheet shows:
  - B2 N = 4 invents a hexagonal floor tiling and smears textures on slow_forward.
  - It darkens and over-saturates on fast_turn.
  - It collapses into coloured block artefacts that compound over time on static.
  - The plan says to try N of at least 4 and the drift guard once. N = 6 and 8 are in the table and remain far from B0. **The drift guard was not run** (it belongs to Phase 4).
- Flicker for B2 is lower than B0 on all three trajectories. That fits B2 copying its own warped previous frame, so on its own it is not a quality signal.

### Oracle preview (PROVISIONAL), same warped start

Run `runs/2026-11-12_064020_oracle_preview`, stride 1. For every frame, the previous frame is the B0 output, and B2 (aligned, pixel) runs at N = 2, 4, 6, 8, 10 from that one start.

| Trajectory | delta | Oracle N distribution | N >= 8 |
|---|---|---|---|
| slow_forward | 0.126 | 6: 4%, 8: 65%, 10: 31% | 96% |
| slow_forward | 0.063 | 10: 1%, >10: 99% | 100% |
| fast_turn | 0.126 | 8: 12%, 10: 87%, >10: 1% | 100% |
| fast_turn | 0.063 | 10: 12%, >10: 88% | 100% |
| static | 0.126 | 2: 99%, 10: 1% | 1% |
| static | 0.063 | 2: 67%, 4: 3%, 6: 2%, 8: 1%, 10: 26% | 28% |

- Mean LPIPS by N (2 / 4 / 6 / 8 / 10):
  - slow_forward: 0.204 / 0.188 / 0.152 / 0.123 / 0.081
  - fast_turn: 0.219 / 0.203 / 0.174 / 0.153 / 0.078
  - static: 0.052 / 0.050 / 0.048 / 0.046 / 0.001
- **The "no headroom" condition of PLAN.md Phase 4 (more than about 70% of frames need N >= 8) holds on both moving trajectories at both deltas.**
- Even N = 10 differs from B0 by about 0.08 on the moving trajectories. That is only because aligned conditioning replaces the unaligned previous frame (same noise, full schedule). Under this oracle definition, aligned conditioning alone uses up most of the 0.126 budget.
- Spearman correlation with oracle N:
  - slow_forward, delta 0.126: fraction valid -0.28 (p 6e-4); disoccluded, motion near 0.
  - fast_turn, delta 0.126: fraction valid -0.25 (p 2e-3), disoccluded +0.26 (p 2e-3).
  - fast_turn, delta 0.063: fraction valid +0.42 (p 7e-8), mean motion -0.29 (p 4e-4).
  - Static: all features are constant, so no correlation is defined.
  - With labels concentrated at 8 and 10, these correlations say little. None reaches the 0.5 that Gate 4 asks for.

### Claude Code's reading (for the team; the gate is a human decision)

1. On this scene the H0 threat holds for the moving trajectories: plain few step from noise (k = 4) is as close to the baseline as two runs of the baseline itself.
2. Warp start with aligned conditioning, as implemented here, moves the output away from the baseline and drifts in closed loop. Unaligned conditioning at N = 4 is much closer (0.065 to 0.095 on the moving trajectories) but still worse than B1 k = 4.
3. The fidelity metric compares two closed loop trajectories. Any method that drifts in its own direction is penalised even if each frame looks fine. The oracle preview isolates single frames, and there warp start at N = 2 is fine on static, yet it still needs N >= 8 when the camera moves.
4. Things not tried that could change the picture:
   - the drift guard
   - region anchoring
   - unaligned B2 at other N
   - warping the irradiance channel
   - a different fill for invalid pixels
   - tuned validity thresholds
   - the outdoor scene, where depth matters

   Also: one scene, one seed, provisional code.

### Part 2: input sensitivity (does the model use our inputs?)

Run `runs/2026-11-12_030425_p0_input_sensitivity` (config `configs/p0_input_sensitivity.yaml`).
Setup: Crytek Sponza, 30 frames, Hillside weights, fp16, 10 steps, `depth_far = 400 m`.

Protocol (`scripts/input_sensitivity.py`):
- The reference is the unmodified baseline, run closed loop with seed 0.
- Each variant replaces **one** input with a constant. Every frame keeps the reference's noise seed, the reference's previous frame (so the ControlLoRA condition is identical), and every other channel unchanged.
- The constant is the input's mean over covered pixels of that frame, except base colour, which is mid grey (0.5) as specified. Sky pixels stay as they were.
- LPIPS (AlexNet) is measured against the unmodified output of the same frame.
- The "seed only" row keeps all inputs and changes only the noise seed. It measures the floor on these exact frames.

| Input replaced by a constant | LPIPS mean | median | p10 to p90 | PSNR mean | mean / 0.063 floor | frames above floor |
|---|---|---|---|---|---|---|
| (none, seed 1 instead of 0) | 0.060 | 0.054 | 0.049 to 0.078 | 26.1 dB | 0.96 | 30% |
| **Base colour (mid grey)** | **0.608** | 0.614 | 0.554 to 0.655 | 15.0 dB | **9.6** | **100%** |
| Normals | 0.027 | 0.023 | 0.021 to 0.032 | 31.1 dB | 0.43 | 3% (1 of 30) |
| Metallic | 0.014 | 0.013 | 0.010 to 0.016 | 34.2 dB | 0.23 | 0% |
| Roughness | 0.010 | 0.009 | 0.008 to 0.011 | 35.7 dB | 0.16 | 0% |
| Depth | 0.006 | 0.005 | 0.004 to 0.008 | 36.8 dB | 0.10 | 0% |
| Irradiance | 0.0003 | 0.0003 | 0.0002 to 0.0004 | 51.7 dB | 0.005 | 0% |

**Plainly: on our scene the model uses the base colour and practically nothing else from the G-buffer.**
- Removing the base colour changes the output almost 10 times as much as changing the noise seed.
- Removing normals, roughness, metallic or depth changes it by less than the seed does (0.43x the floor or less).
- The irradiance channel has no measurable effect: 0.0003, about 1/200 of the floor.
- The seed only row (0.060) reproduces the Phase 0 same-previous-frame floor (0.063).

What this does and does not show:
- It tests the G-buffer channels with the previous frame held fixed. It does not test the other conditioning path, the ControlLoRA previous frame latent. That path plus the base colour may carry almost all the information the model uses.
- "Constant = frame mean" removes spatial information but keeps the average level. A different constant (for example all zeros) could have a larger effect. That was not measured.
- One scene (Crytek Sponza), one environment model (Hillside), one trajectory. The repeat on the replacement indoor asset is below.

**Repeat on Bistro interior (PROVISIONAL, overnight).** Run `runs/2026-11-12_073025_p0_input_sensitivity_bistro_int`. Same protocol, first 30 frames of the slow_forward pack sequence.

| Input replaced by a constant | LPIPS mean | median | mean / 0.063 floor | frames above floor |
|---|---|---|---|---|
| (none, seed 1 instead of 0) | 0.055 | 0.049 | 0.87 | 10% |
| **Base colour (mid grey)** | **0.468** | 0.467 | **7.4** | **100%** |
| Normals | 0.049 | 0.041 | 0.77 | 10% |
| Metallic | 0.020 | 0.016 | 0.31 | 3% |
| Depth | 0.0019 | 0.0016 | 0.03 | 0% |
| Roughness | 0.0017 | 0.0015 | 0.03 | 0% |
| Irradiance | 0.0004 | 0.0002 | 0.006 | 0% |

**Same verdict on Bistro interior: the model uses the base colour and nothing else above the seed noise.** Normals come closest (0.049 against 0.055 for the seed alone), but stay below the seed difference.

### Part 3: replacement assets and 0C rerun (PROVISIONAL, overnight 2026-11-12)

- **Assets:** Amazon Lumberyard Bistro, **CC BY 4.0** (licence text read from `LICENSE.txt` inside the archive; `docs/ASSETS.md`). The interior is the indoor scene, the exterior the outdoor one. Intel Sponza was rejected because its licence file opens with "For personal use and educational use. Limited commercial use", which conflicts with the CC BY 4.0 text that follows. Crytek Sponza is retired.
- **New evidence image `docs/img/gate0_frames.png`**, renders of Bistro only, frames 0, 6, 12, 17, 23, 29 (30 frame closed loop, seed 0, fp16, `depth_far = 400 m`). Rows from top to bottom:
  - Bistro interior with Hillside weights (`runs/2026-11-12_043227_p0_hillside_bistro_int_gate0`): output, base colour, normals.
  - Bistro exterior street with DowntownWest weights (`runs/2026-11-12_043359_p0_downtownwest_bistro_ext_gate0`): output, base colour, normals.
  - Claude Code's observation, for the human to judge: both keep the scene layout, and both are stable over the 30 frames. The interior gets the warm lamp lit Hillside look. The exterior is darker and duller than a sunny street and drifts slightly darker after frame 0. Both show blocky, posterised colour areas.
- **0C depth scale check on Bistro** (16 frames each). Only frame 0 has a lit Cycles render now, so "vs Cycles" uses frame 0 only. The temporal column is the mean LPIPS between consecutive outputs, which needs no ground truth.

| Scene / weights | `depth_far` | LPIPS vs Cycles stand-in (frame 0) | LPIPS consecutive outputs | run |
|---|---|---|---|---|
| interior / Hillside | 30 m | 0.543 | **0.281** (unstable) | `2026-11-12_042541_p0c_bistro_int_far30` |
| interior / Hillside | 100 m | 0.390 | 0.062 | `..._042642_..._far100` |
| interior / Hillside | **400 m** | 0.385 | 0.064 | `..._042723_..._far400` |
| interior / Hillside | constant white | 0.375 | 0.062 | `..._042804_..._depth_constant_white` |
| exterior / DowntownWest | 30 m | 0.410 | 0.054 | `2026-11-12_042847_p0c_bistro_ext_far30` |
| exterior / DowntownWest | 100 m | 0.369 | 0.061 | `..._042940_..._far100` |
| exterior / DowntownWest | **400 m** | 0.369 | 0.063 | `..._043021_..._far400` |
| exterior / DowntownWest | constant white | **0.468** | 0.094 | `..._043102_..._depth_constant_white` |
| exterior, 400 m, no sky injection | 400 m | 0.369 | 0.063 | `..._043143_..._no_sky_inject` (identical: this view has no sky pixels) |

- `depth_far = 400 m` stays a good choice on both scenes.
- New: **outdoors the depth channel does matter.** Removing its information (constant white) is clearly worse (0.468 against 0.369). Indoors it still makes no difference. The input sensitivity table above was measured on Crytek Sponza indoors only; it was not rerun on Bistro tonight.

Consequences for the project (Claude Code's reading, for the team to discuss):
1. The geometry is not what the network renders from. That does not touch the method: reprojection and validity come from our float depth buffer, not from the network's input channels.
2. It may matter for H3 (aligned versus unaligned conditioning). If the model leans on the previous frame and the base colour, feeding it a correctly warped previous frame could matter more than any G-buffer channel.
3. For the report: the pretrained model on out of domain scenes behaves roughly like "base colour plus previous frame to image". This should be stated as a threat to validity.

## Salvage gates (preregistered 2026-11-21, before any Salvage run; never edited afterwards)

Branches: exp/cuda-kernels, exp/move1-systems, exp/move2-generality, exp/cuda-raster-draft, all from
exp/measurement-v2. Gates and metrics below are copied from the overnight brief and are fixed. The
clarifications marked "pre-run note" only say how an undefined word is measured; they were written
before any kernel, GTAA output or Move 2 output existed.

- **G-K1 reprojection kernel.** Max abs error vs the verified PyTorch reference (`src/wpr/reproject/reproject.py`)
  <= 1e-4 (fp32) on the warped image; validity mask agreement >= 99.9% of pixels; p50 runtime faster than the
  reference on the local 3070.
- **G-K2 GTAA kernel.** Fused kernel matches its own PyTorch reference (`gtaa_ref.py`) to <= 1e-3 max abs error.
- **G-M1 GTAA quality**, Bistro interior AND exterior, same seeds per frame, flicker and quality metrics as
  defined in `docs/EVAL_PROTOCOL.md`:
  (a) flicker reduction >= plain TAA's flicker reduction (existing TAA implementation, unchanged);
  (b) error inside disoccluded regions (validity mask = 0) lower than plain TAA by >= 10% relative;
  (c) per-frame quality ratio to the seed floor no worse than plain TAA;
  (d) FREEZE and BLUR sanity baselines must FAIL the same tests, or the test is invalid.
- **G-M2 UNet acceleration.** UNet stage speedup >= 1.3x vs fp16 eager; output LPIPS vs fp16 eager at the same
  seed and same inputs <= 0.01.
- **G-G1 generality.** Second model, Gate A definitions reused exactly (`scripts/gate_a_demod.py`). Replicates if
  albedo x smooth-shading share >= 90% AND fine-scale shading holds >= 50% of flicker. Partial if one holds.
  Fails if neither holds.

Pre-run notes (operationalisation only, no threshold changed):
1. "Plain TAA" = `scripts/decoder_eval.py` / `scripts/decoder_flicker_openloop.py` TAA: exponential blend
   `out = a*cur + (1-a)*warp(prev_out)` on valid pixels, `out = cur` on invalid pixels, with the exact reference
   reprojection. GTAA is compared with plain TAA at the SAME alpha (0.1 default; 0.2 and 0.4 also reported).
2. Plain TAA already rejects invalid pixels (alpha = 1) with the same validity mask GTAA uses. Therefore inside
   validity = 0 both output the current frame and (b) is expected to tie at 0% improvement, i.e. to FAIL. It is
   run and reported as defined; it is not redefined. A supplementary (non-gate) number on the one pixel boundary
   ring of the mask is reported separately and labelled supplementary.
3. "Error" for (b) and "per-frame quality ratio to the seed floor" for (c): LPIPS (AlexNet) of the method output
   against the same-seed, same-history raw (un-accumulated) frame, divided by the per-frame seed floor from
   EVAL_PROTOCOL.md; (b) uses the mean per-pixel LPIPS map over validity = 0 pixels. "Flicker reduction" =
   1 - flicker(method)/flicker(raw), flicker as in EVAL_PROTOCOL.md. FREEZE and BLUR are passed through the
   same four tests; if either passes (a)-(c) on > 10% of frames the test is reported invalid.
4. Latency is measured only on the local RTX 3070, nothing else running on it. Kaggle T4 numbers are never
   quoted next to it.
5. Vast.ai: the brief's budget cap was left as the literal placeholder "<CAP>". Treated as USD 0: no Vast.ai
   instance is created in this run.
6. If G-M1 or G-K* are reported "blocked" it means the measurement could not be produced, not that it failed.

## Closeout gates (preregistered 2026-11-21, before any Closeout run; never edited afterwards)

Branch exp/closeout from the tip of exp/cuda-kernels (6d9b530). The Salvage gates above are not changed.

- **G-M1 (GTAA) is closed as a negative result.** No retuning of GTAA, its clamp or its alpha in this run.
- **G-G1R** (Move 2 rerun with corrected inputs): identical thresholds and definitions to G-G1: replicates if albedo x smooth-shading share (M1) >= 0.90 AND the fine-scale shading share of flicker (M2 flicker, S_high) >= 0.50; partial if exactly one holds; fails if neither holds.
  Aggregation as fixed in docs/SESSION_LOG.md for G-G1 (medians per trajectory, a condition holds if it holds on at least 2 of 3 trajectories). Only the INPUTS to RGB<->X are corrected (conventions read from its official code and README only,
  never chosen by looking at metrics or image quality). The decomposition (`scripts/gate_a_demod.py`) is unchanged. Two configurations, identical frames, seeds and protocol: (i) corrected normals, no irradiance; (ii) corrected normals + irradiance.
  Final wording for Move 2 is one of: replicates / partial / fails with valid inputs / no valid test.
- **G-TRT**: the TensorRT UNet is reported as a speed number only, no pass/fail on speed. Validity condition: LPIPS vs fp16 eager at the same seed and inputs <= 0.01; otherwise the number is not reported.
- **G-R1**: the rasterizer meets the PLAN.md Phase 1 criteria on >= 9 of 10 views (the same 10 views as `runs/2026-11-21_054701_raster_vs_blender`: interior fast_turn and slow_forward, frames 0, 30, 60, 100, 140) for EACH of: coverage IoU > 0.995; depth relative error < 1e-3 on >= 99.5% of pixels; median normal angular error < 1 degree.

Pre-run notes: (1) the exploratory albedo-gap test (2d) is not a gate. (2) CIs for latency are bootstrap (2000 resamples) over >= 5 repeated runs. (3) No Vast.ai instance is created.
