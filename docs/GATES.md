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
- One scene (Crytek Sponza), one environment model (Hillside), one trajectory. Whether the same holds on the replacement assets (Part 3) is to be checked.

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
