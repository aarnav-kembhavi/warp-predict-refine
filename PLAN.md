# PLAN.md: Warp, Predict, Refine

Geometry guided compute reduction for G-buffer diffusion rendering.
Joint semester project for CGVR (CS373IA) and PAGP (CS372IA).

This file is the implementation plan for Claude Code. Read it fully before touching anything. Work phase by phase. Do not skip gates.

---

## 0. Rules for Claude Code

1. **Never invent a number.** Every figure in a report, table, or commit message must come from a logged run under `runs/`. If something was not measured, write "not measured".
2. **Stop at every gate.** A gate is a decision the human makes. When you reach one, write the evidence to `docs/GATES.md` (numbers, plots, sample images), summarise it, and wait. Do not continue past a failed or unreviewed gate.
3. **Verify before relying.** Section 2 lists facts tagged `[U]` (unverified). Each one must be checked against the actual code or measured, and the answer written to `docs/CONVENTIONS.md`, before any code depends on it.
4. **Config driven, seeded, logged.** Every experiment is one YAML config plus one seed, and writes one directory `runs/<date>_<id>/` containing the config, git commit hash, per frame CSV, and summary JSON. Never overwrite a run.
5. **Tests first for geometry.** Projection, rasterization and reprojection have exact answers. Write the test before the kernel.
6. **Frames stay on the GPU.** In any timed path there are no PNG round trips and no `.cpu()` calls. File I/O is for datasets and debugging only.
7. **Small commits**, one logical change each. Keep `docs/RESULTS.md` updated at the end of every phase.
8. **Do not expand scope.** No state space models, no spatial step allocation, no extra controllers unless the phase says so. The cut order in Section 6 only ever removes work.
9. **Thresholds are fixed before test data is seen.** Tune on training and validation trajectories only.

---

## 1. What we are building

**Setting.** A rasterizer produces a G-buffer per frame (depth, normals, base colour, roughness, metallic). FrameDiffuser (Stable Diffusion 1.5 + ControlNet + ControlLoRA) turns it into a lit frame using 10 denoising steps, starting from noise every frame, conditioned on the unaligned previous output.

**Idea.** The rasterizer knows the exact depth and camera motion, so it can reproject the previous output into the current view and mark exactly which pixels are still valid. Start denoising from the warped frame and run fewer steps. Choose the step count per frame from geometry statistics that exist before any diffusion runs.

**The one claim.** Rasterizer derived validity predicts how many denoising steps a frame needs, better than fixed step counts and better than runtime feedback alone.

**Hypotheses.**
- H1 (core): geometry features predict the oracle step count.
- H2: warp start plus geometry chosen steps stays within a quality threshold of the 10 step baseline at clearly lower latency.
- H3: feeding the aligned (warped) previous frame as temporal conditioning reduces flicker.
- H0 (the threat): a fixed few step setting with no geometry is already as good. If true, the contribution is gone. Tested early.

**Non goals.** Real time. A new generative model. Training or fine tuning the diffusion model. Any VR or deadline claim beyond reporting latency.

**Honest expected outcome.** A complete course project in every branch. A workshop level paper only if Gates 3 and 4 pass.

---

## 2. Environment and known facts

**Hardware.** Lenovo Legion 5 laptop, RTX 3070 with 8 GB VRAM, Windows. Vast.ai is available for long batch jobs (oracle labelling).

**OS decision.** Use WSL2 with Ubuntu 22.04 for everything. Reasons: `torch.compile`, CuPy and most research repos behave better on Linux. `[U]` Nsight Compute hardware counters may be limited under WSL2. If they are, run kernel level profiling on a Vast.ai Linux instance and say so in the report.

**Laptop timing hygiene.** Thermal throttling makes timings noisy. For every timing run: plug in, performance power mode, 20 warm up frames discarded, report median and p99 over at least 200 frames, record GPU temperature at start and end.

**Stack.** Python 3.10, PyTorch (CUDA 12.x build), diffusers, CuPy (for hand written CUDA kernels through `RawModule`, shared with torch via DLPack with zero copy), lpips, scikit-image, pytest, matplotlib, pandas.

**Base system facts.** These come from an earlier literature pass. Treat each as `[U]` until checked in the repo.
- Repo: `github.com/cgtuebingen/FrameDiffuser`, MIT licence. Weights: `huggingface.co/Obeisswenger/FrameDiffuser-Models`, six Unreal Engine environments (DowntownWest, Hillside, CityPark, CitySample, ElectricDreams, DerelictCorridor).
- Files of interest: `inference.py`, `pipeline.py`, `model.py`, `GBufferDataset.py`, `gbuffer_masking_utils.py`.
- Input: folders of PNG frames named BaseColor, Normals, Depth, Roughness, optional Metallic, plus FinalImage.
- ControlNet takes 10 channels: 9 G-buffer channels plus 1 irradiance channel computed from the previous output divided by previous base colour.
- ControlLoRA conditions on the previous frame encoded to VAE latent space.
- 10 steps, DPMSolver scheduler, guidance scale 1.0, about 1 FPS on an RTX 4090.
- Authors report: the VAE cycle is the main flicker source; quality drifts on long near static sequences; models are environment specific.

**Must be answered in Phase 0 and written to `docs/CONVENTIONS.md`:**
1. Depth encoding (linear, normalised, inverse; near and far; bit depth).
2. Normal encoding (world or camera space; axis convention; `[0,1]` remap).
3. Roughness, metallic and base colour ranges and colour space.
4. Sky mask rule.
5. How frame 0 is supplied.
6. Whether the pipeline can start from a partially noised latent, or what must change in `pipeline.py` to allow it.
7. Native inference resolution and whether 512x512 is acceptable.
8. Whether sample G-buffer sequences ship with the repo or the weights.
9. Whether the previous frame latent computed for ControlLoRA can be reused as the denoising start latent (this would make the warp start free of an extra VAE encode).

---

## 3. Repository layout

```
wpr/
  PLAN.md
  CLAUDE.md                  short copy of Section 0
  docs/
    CONVENTIONS.md           verified facts about FrameDiffuser inputs
    GATES.md                 evidence and decision for each gate
    RESULTS.md               running results, one section per phase
  configs/                   one YAML per experiment
  third_party/FrameDiffuser/ git submodule, never edited in place
  src/wpr/
    raster/
      kernels/               *.cu  (vertex transform, binning, tile raster)
      rasterizer.py  scene.py  camera.py  gbuffer_io.py
    reproject/
      kernels/               reproject.cu  reduce.cu
      reproject.py  features.py  debug_viz.py
    diffusion/
      fd_wrapper.py          thin wrapper around FrameDiffuser, GPU tensors in and out
      warp_start.py          partial noise start, aligned conditioning
      profiler.py            per stage timing
    control/
      fixed.py  feedback.py  rule.py  learned.py  closed_loop.py
    eval/
      metrics.py  flicker.py  oracle.py  pareto.py
    pivot_b/                 only used if the project pivots
      trace_sim.py
  scripts/                   entry points, one per experiment type
  tests/
  data/                      gitignored: assets, trajectories, G-buffers
  runs/                      gitignored: experiment outputs
```

---

## 4. Phases

Effort is in focused working days. GPU hours are listed separately because they run overnight.

### Phase 0: Setup and the three early checks (3 to 4 days)

**0A. Environment.**
- Set up WSL2, CUDA, the conda env, the repo skeleton, the submodule, CI style `pytest` run.
- Download the Hillside and DowntownWest weights.
- Acceptance: `pytest` passes on a trivial test; `nvidia-smi` works inside WSL2; a CuPy `RawKernel` hello world runs and shares a tensor with torch through DLPack.

**0B. Run and profile the baseline.**
- Run unmodified FrameDiffuser on any sequence available (shipped sample if one exists, otherwise 0C output).
- Write `diffusion/profiler.py`. With `torch.cuda.synchronize()` around each stage, measure per frame: G-buffer preprocessing, VAE encode of previous frame, ControlNet per step, UNet per step, scheduler, VAE decode, anything else. fp32 and fp16.
- Record peak VRAM.
- Compute `t_fixed` (everything that runs once per frame), `t_step` (per denoising step), and `f = t_fixed / (t_fixed + 10 * t_step)`.
- Also measure the **seed noise floor**: run the 10 step baseline twice on the same 50 frames with different noise seeds and report LPIPS and PSNR between the two. This is the smallest difference that means anything. Every later threshold is set relative to it.

**0C. Own G-buffers through the pretrained model.**
- Fastest path first: Blender Python script that renders Sponza (Khronos glTF sample asset, check the licence) along a short camera path and exports depth, normals, base colour, roughness, metallic in the conventions written in `docs/CONVENTIONS.md`.
- Feed 30 frames to FrameDiffuser with the Hillside weights (indoor) and view the output.
- If the output is broken, separate the two causes: convention mismatch (fixable) versus domain gap (not fixable without Unreal data). Test by perturbing one convention at a time.

**0D. Pivot insurance (optional, 2 days, no GPU).** Build `pivot_b/trace_sim.py` as described in Section 5. Only do this if 0B or 0C looks shaky.

> **GATE 0. Stop and report.**
> - 0B: runs within 8 GB. Report seconds per frame, `f`, and the noise floor.
>   - `f <= 0.35`: pass.
>   - `0.35 < f <= 0.5`: marginal. Continue only with a plan to cut fixed cost (reuse the conditioning latent as the start latent, latent space warp, a tiny VAE decoder such as TAESD checked for quality).
>   - `f > 0.5` with no lever: the speedup ceiling at 3 steps is under about 1.5x. Recommend pivot.
> - 0C: show the human 6 output frames. Human decides plausible or garbage. Garbage with no convention fix means pivot to Track B.

### Phase 1: CUDA rasterizer and G-buffers (5 days)

This is the main CGVR deliverable and a large part of the PAGP one. It replaces Blender as the G-buffer source.

**Tasks.**
1. `scene.py`: load glTF (meshes, per vertex normals, UVs, base colour and metallic roughness textures) into GPU arrays.
2. `camera.py`: intrinsics, look-at view matrix, perspective projection matrix, and nine scripted trajectories of 300 frames each: slow forward, fast forward, strafe, slow turn, fast turn, orbit, static, stop and go, mixed random walk. Poses saved as 4x4 world to camera matrices.
3. Kernels, tile based, written as `.cu` files:
   - Vertex stage: model to world to view to clip, perspective divide, viewport mapping.
   - Clipping against the near plane (clip triangles, do not just cull), back face culling.
   - Binning: triangle to 16x16 pixel tile lists (count pass, prefix sum, fill pass).
   - Tile raster: edge functions, perspective correct barycentrics, z-buffer test, attribute interpolation, texture lookup with bilinear filtering.
   - Output: linear view depth, world space normal, base colour, roughness, metallic, coverage mask.
4. `gbuffer_io.py`: convert internal buffers to the exact FrameDiffuser conventions. Keep the internal float buffers for reprojection (never reproject from 8 bit PNG depth).
5. Reference check: render the same 5 frames in Blender and compare.

**Acceptance.**
- Unit tests: a single known triangle, two overlapping triangles (depth order), a triangle crossing the near plane, a back facing triangle.
- Against the Blender reference on covered pixels: coverage IoU above 0.995, depth relative error under 1e-3 on at least 99.5% of pixels, normal angular error under 1 degree median.
- Benchmark table: milliseconds per frame per kernel at 512x512 for each scene.

> **GATE 1.** Reference comparison images and the error table in `docs/GATES.md`. FrameDiffuser output from own rasterizer G-buffers must look the same as from the Blender G-buffers in 0C.

### Phase 2: Reprojection and validity (3 days)

**Tasks.**
1. `reproject.cu`, one thread per current pixel, reverse (gather) reprojection:
   - Back project with current linear depth and inverse intrinsics, move to world, move to previous camera, project.
   - Bilinear sample of previous output, previous depth, previous normal, previous base colour.
   - Tests fused into the same pass: in bounds, depth consistent (relative error under `tau_d`), normal consistent (angle under `tau_n`), base colour consistent (distance under `tau_c`).
   - Per pixel outputs: warped colour, valid flag, reason code (out of bounds, disoccluded, normal, colour), motion magnitude in pixels, local depth gradient, specular risk = `(1 - roughness) * angle between old and new view directions`.
2. `reduce.cu`: frame level and 16x16 tile level statistics in one pass (block reductions, histogram for the 95th percentile of motion).
3. `features.py`: the frame feature vector, about 14 numbers: fraction valid, fraction disoccluded, fraction out of bounds, mean and p95 motion, depth edge density, mean specular risk over valid pixels, camera translation and rotation magnitude, frames since last full refresh, previous step count, and the runtime residual (difference between the previous output and the output before it warped forward, over valid pixels; uses no ground truth).
4. `debug_viz.py`: side by side video of current base colour, warped previous output, validity mask coloured by reason code.
5. Second variant of the warp at latent resolution (1/8) for the latent space ablation.

**Acceptance.**
- Exactness test: warp the rendered base colour of frame t-1 into frame t. Base colour does not depend on view, so on valid pixels it must match the rendered base colour of frame t. Require PSNR above 35 dB on every trajectory.
- Disocclusion test: compare the valid mask against a brute force ground truth (render frame t-1 depth, forward project every pixel, mark what is covered). Mask IoU above 0.97.
- Static camera gives 100% valid. A pure fast turn gives an out of bounds strip of the analytically expected width.
- Kernel time reported. Target under 1 ms at 512x512.

> **GATE 2.** Test numbers plus the debug video for the fast turn and orbit trajectories.

### Phase 3: Baselines and warp start denoising (5 days)

**Tasks.**
1. `fd_wrapper.py`: FrameDiffuser as a function from GPU tensors (G-buffer, previous output, optional start latent, step count, seed) to a GPU tensor. No file I/O.
2. `warp_start.py`: start from the warped previous frame. Use the scheduler's own `add_noise` at the timestep where N steps remain on the 10 step schedule, then run the last N steps. Handle the multistep solver state correctly when starting mid schedule.
3. Methods to implement, all run **closed loop** (each method's previous frame is its own previous output):
   - B0: baseline, 10 steps from noise, unaligned conditioning.
   - B1: fixed k steps from noise on a k step schedule, k in {2, 4, 6, 8}.
   - B1b: fixed k steps with a few step LoRA (LCM style), only if it loads alongside ControlLoRA. `[U]`. If it does not stack within half a day, record that and move on.
   - B2: warp start plus fixed N, N in {2, 4, 6, 8}.
   - Ablation switches on B2: pixel space warp versus latent space warp; aligned versus unaligned temporal conditioning; warped versus unwarped irradiance channel.
4. `metrics.py` and `flicker.py`:
   - Fidelity against B0 for the same frame and seed: LPIPS, PSNR, SSIM, also split by valid and invalid regions.
   - Temporal: L1 between the output and the geometry warped previous output over valid pixels; frame to frame difference in static regions.
   - Note in the report that B0 has zero fidelity error by construction, so temporal metrics are reported beside fidelity, never alone.
5. Run on scene 1, trajectories slow forward, fast turn, orbit, static. 150 frames each is enough for this phase.

**GPU time.** Roughly one to two nights.

> **GATE 3. This is the H0 gate. Stop and report.**
> Fix these before looking at results: `delta` = 2x the seed noise floor LPIPS from Phase 0.
> - Pass: at N = 4, warp start has median LPIPS at most half of from-noise at k = 4, and reaches `delta` on most slow motion frames, and flicker is no worse than B0.
> - Fail type 1: from-noise few step (B1 or B1b) is already within `delta`. The contribution is gone. Recommend pivot or a characterization report.
> - Fail type 2: warp start at low N shows artifacts or drift on every trajectory. Try N of at least 4 and the drift guard once. If still failing, the project becomes a study of why, using Phase 4 only.
> Include the static trajectory result explicitly. That is where drift shows first.

### Phase 4: Oracle study, the core result (6 days)

**Tasks.**
1. `oracle.py`: for each frame, from the same warped start, run N in {2, 4, 6, 8, 10}, compute LPIPS against the 10 step reference, and label the frame with the smallest N under `delta`. Store all five LPIPS values so `delta` can be changed later without rerunning.
2. Run on 2 scenes x 4 training trajectories (slow forward, fast forward, strafe, orbit) plus validation (stop and go). Subsample every second frame if GPU time is short. Use Vast.ai for this job.
3. Analysis notebook, saved as a script:
   - Distribution of oracle N per trajectory. **If more than about 70% of frames need N of 8 or more, there is no headroom. Report that immediately.**
   - Spearman correlation of every feature with oracle N.
   - Feature group ablation: geometry only, runtime residual only, both.
   - The key figure: oracle N over time for one trajectory with fraction valid, motion and specular risk plotted underneath.
4. `control/rule.py`: thresholds on fraction valid, disocclusion and motion, fit on training trajectories. `control/feedback.py`: step count driven by the runtime residual only (the no geometry controller).
5. Drift guard: force a full 10 step refresh from noise when frames since refresh passes a limit or the runtime residual passes a threshold.

**GPU time.** Estimate 8 to 15 hours, measure on 50 frames first and extrapolate.

> **GATE 4. This is the H1 gate. Stop and report.**
> - Pass: on held out trajectories, the rule score has Spearman correlation of at least 0.5 with oracle N, and the rule controller beats every fixed N at one or more points on the latency versus LPIPS plot, and it beats the feedback only controller.
> - Fail: geometry does not predict. This is still a reportable negative result. Skip Phase 5, go to Phases 6 to 8 and write it as a characterization study.

### Phase 5: Learned controllers and closed loop (4 days)

Only if Gate 4 passed.

**Tasks.**
1. `learned.py`, in this order, stopping when the next one stops helping: gradient boosted trees on the feature vector; small MLP; MLP on exponentially smoothed features; GRU. Ordinal loss with a higher cost for under allocating. Split by trajectory, never by frame.
2. `closed_loop.py`: run the controller on training trajectories, relabel with the oracle along its own trajectory, aggregate, retrain. Two rounds.
3. Deadline guard: `N = min(N_controller, floor((budget - t_fixed) / t_step))`, with `t_fixed` and `t_step` from the profiler.
4. Report agreement with the oracle, fraction of under allocated frames, and savings left on the table versus the oracle.

> **GATE 5.** If the rule controller captures most of the oracle's savings, the rule is the method and the learned models are an ablation table. Say so plainly. No state space model unless the GRU clearly beats the smoothed MLP, and then only as one extra row.

### Phase 6: GPU engineering and profiling (4 days)

This is the PAGP deliverable. Parts can run in parallel with Phases 4 and 5 while oracle jobs occupy the GPU overnight.

**Tasks.**
1. Pipeline optimizations, each measured alone and kept only if it helps without visible artifacts: fp16, `channels_last`, scaled dot product attention, `torch.compile`, tiny VAE decoder, reuse of the conditioning latent as the start latent.
2. CUDA streams: rasterize and reproject frame t+1 on a second stream while frame t is denoising. Measure the overlap benefit.
3. Kernel study of the hand written kernels (binning, tile raster, reprojection, reductions): occupancy, memory versus compute bound, effect of tile size, coalescing, fusing the validity tests into the reprojection pass versus separate passes. One before and after table per kernel.
4. Stage breakdown stacked bars for N = 10 and N = 3. This figure shows the fixed cost floor and the Amdahl limit, and belongs in the main report.
5. Latency model `t(N) = t_fixed + N * t_step` checked against measurements.

**Acceptance.** `docs/RESULTS.md` has the "where the time goes" table before and after each optimization, with median and p99.

### Phase 7: Full evaluation (5 days)

**Tasks.**
1. Freeze all thresholds and models. Commit. Tag the commit.
2. Run every method on the held out set: fast turn and mixed random walk on both scenes, plus the static trajectory for drift. All closed loop.
3. Methods: B0, B1, B1b if available, B2, feedback only controller, rule controller, best learned controller, oracle.
4. Ablations: pixel versus latent warp; aligned versus unaligned conditioning; each feature group removed; drift guard on and off; threshold sensitivity.
5. Outputs: Pareto plot (latency versus LPIPS, one curve per method); main table (mean steps, FPS, p50 and p99 frame time, LPIPS, PSNR, flicker, VRAM); oracle versus predicted N plot; stage breakdown; failure gallery (specular surfaces, disocclusion seams, static drift); side by side demo video with step count overlay.
6. Report per trajectory numbers, not only means.

**GPU time.** Two to four nights.

### Phase 8: Report and paper draft (5 days)

1. Course report with one section per course mapped to the syllabus. CGVR: viewing pipeline, projection, clipping, visible surface detection, raster algorithms, disocclusion. PAGP: kernels, binning and prefix sums, streams, fusion, profiling, Amdahl analysis.
2. Paper draft framed as an empirical study. Claim sentence: "We investigate whether exact rasterizer derived correspondence, available before diffusion runs, predicts per frame denoising need."
3. Threats to validity stated by us: environment specific weights, no ground truth for our scenes, two scenes, oracle defined relative to the 10 step output.
4. Before submitting anywhere, redo the literature check for work published after October 2026.

---

## 5. Pivot Track B: multi viewer decode sharing for anchor based splats

Use only if Gate 0 or Gate 3 fails. Kept short on purpose.

**B0. Trace study, no GPU (2 to 3 days).** Inputs: anchor positions of a Scaffold-GS scene, head pose traces from EyeNavGS (`symmru.github.io/EyeNavGS`; 46 participants, 12 scenes, 8 of them the standard pretrained 3DGS scenes; note the dataset applies tilt and scale correction per scene, so alignment must be checked). Simulate K viewers replaying traces with random time offsets. Count anchor decodes under: no cache; per viewer temporal cache; cache shared across viewers. Metric: `S12 = 1 - decodes(shared) / decodes(per viewer)`. Sweep K in {2, 4, 8} and angle thresholds. Control: shuffled traces across scenes.
> Gate B0: `S12` of at least 15% at K = 4 with realistic thresholds. Below 10%, write it up as a negative measurement study and stop building.

**B1. Decode share (3 days).** Train 3 Scaffold-GS scenes. Profile decode time versus projection, sort and blend on the 3070.
> Gate B1: if decode is under about 15% of frame time on these scenes, the ceiling is too low.

**B2. Batched, deduplicated decode (7 days).** Visibility kernel per viewer, GPU hash dedupe keyed by (scene, anchor, view bin, distance bin), one decode launch for all viewers, per viewer projection and rasterization unchanged.

**B3. Sharing rule (5 days).** Per anchor view sensitivity measured offline, per anchor tolerance at runtime, quality versus saving curves against unshared decode.

**B4. Evaluation (5 days).** Baselines: independent rendering, time slicing, MPS, per viewer cache. Metrics: decode ms saved, p99 frame time, viewers per GPU, PSNR and LPIPS versus unshared.

**B5. Report (5 days).**

---

## 6. Cut order when time runs short

Remove from the top. Never cut a gate.

1. Second scene in the learned controller training (keep it for evaluation only).
2. GRU and all learned controllers beyond gradient boosted trees.
3. B1b (few step LoRA baseline), but only if it failed to stack. If it stacks, it is not cuttable, because a reviewer will ask for it.
4. Latent space warp ablation.
5. CUDA streams overlap.
6. Closed loop retraining rounds (keep closed loop evaluation).
7. Phase 5 entirely. The rule controller plus the oracle study is a complete project.

Minimum complete project: Phases 0 to 4, the kernel study from Phase 6, and a reduced Phase 7 on one scene.

---

## 7. Experiment log

One row per run in `runs/index.csv`, appended automatically:

`run_id, date, commit, config, gpu, precision, scene, trajectory, resolution, method, N_or_controller, seed, mean_steps, lpips, psnr, ssim, flicker, ms_p50, ms_p99, vram_mb, notes`

---

## 8. What the human does, not Claude Code

1. Ask the PAGP examiner whether a hand written tile rasterizer, a reprojection kernel and a profiling study meet the course bar. Do this before Phase 1 ends.
2. Give the real submission deadline so the cut order can be applied up front.
3. Look at the images at Gate 0 and Gate 3. "Plausible" is a human call.
4. Decide at each gate. Claude Code presents evidence, it does not decide to pivot.
5. Start and pay for Vast.ai jobs.
