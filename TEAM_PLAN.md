# TEAM_PLAN.md: three people, three tracks, one scoreboard

Companion to `PLAN.md`. `PLAN.md` says what gets built and where the gates are. This file says who builds what, how three people work at the same time without blocking each other, and how anyone can try their own ideas without breaking the shared result.

Read `PLAN.md` first, then this, then `docs/GATES.md` for where the project stands.

---

## 1. Where things stand

- Phase 0 is done. FrameDiffuser runs on a 3070 in fp16: 4.95 GB VRAM, 2.38 s per frame at 10 steps.
- Fixed per frame cost is only 13% of frame time, so cutting steps pays off. Ceiling at 3 steps is about 2.55x.
- Almost all fixed cost is the VAE: 235 ms decode, 111 ms encode.
- Seed noise is large: LPIPS 0.107 between two free running seeds, 0.063 when both get the same previous frame. A fixed seed reproduces exactly.
- The pretrained model nearly ignores the depth channel on our scene. Reprojection is unaffected because it reads our float depth buffer, but it means our scene is out of distribution for the model. An input sensitivity check on the other channels is pending.
- Gate 0 is waiting on a human look at the output frames.

**The project in one paragraph.** A rasterizer makes a cheap G-buffer. A diffusion model repaints it into a lit frame in 10 steps, from scratch every frame. We reproject the previous output using exact depth and camera motion, mark which pixels are still valid, start denoising from that, and run fewer steps. The research claim is that geometry predicts how many steps a frame needs.

---

## 2. The three tracks

Each track has one owner. The owner decides how things are done inside the track. Nobody decides alone on anything in Section 4 (interfaces) or Section 7 (gates).

| Track | Owner | GPU need | Owns | Course weight |
|---|---|---|---|---|
| **G: Geometry and kernels** | Person 3 (the weaker GPU) | Low. Kernels use well under 1 GB | `src/wpr/raster/`, `src/wpr/reproject/`, camera paths, all hand written CUDA | CGVR core, PAGP kernels |
| **D: Diffusion pipeline** | Person 1 (Aarnav, 3070, pipeline already running) | Full | `src/wpr/diffusion/`, baselines, warp start, pipeline speed work | PAGP profiling, ML |
| **E: Evaluation and control** | Person 2 (3070) | Full, long overnight jobs | `src/wpr/eval/`, `src/wpr/control/`, oracle study, controllers, all plots | ML, the scientific result |

Why this split:
- Track G needs almost no VRAM, so the weaker card loses nothing.
- Track D is the integration spine and its owner already has the pipeline working.
- Track E runs the longest jobs and needs a full strength card every night.

Persons 1 and 2 can swap tracks before Sprint 1 starts if they prefer. After that, ownership stays fixed.

**Each track ends with its own result**, so each person has something that is theirs:
- G: a verified tile based CUDA rasterizer and a reprojection kernel, with a kernel performance study.
- D: the warp start method, its ablations, and the latency breakdown.
- E: the oracle study (does geometry predict compute need) and the controllers.

---

## 3. How nobody blocks anybody

The obvious dependency chain is rasterizer, then reprojection, then warp start, then evaluation. Three people cannot work in a chain. Two tricks remove it.

**Trick 1: interim data.** Phase 0 already exports G-buffers from Blender. A standard sequence pack (Section 5) is exported from Blender in the agreed format. Tracks D and E work on that pack from day one. When Track G's rasterizer passes its checks, the pack is regenerated from it and nothing else changes.

**Trick 2: slow reference first, fast kernel second.** Every kernel has a slow, simple PyTorch reference written first, behind the same function signature. Track D writes the reference reprojection in about a day using `grid_sample`. Track G's CUDA kernel must then match it within tolerance. The reference unblocks everyone and becomes the test oracle for the kernel.

---

## 4. Interfaces (frozen; change only with all three agreeing)

Kept in `docs/INTERFACES.md` with a version number. A change needs a pull request approved by all three.

**Conventions.** Camera is OpenCV style: +X right, +Y down, +Z forward. Poses are 4x4 world to camera, float64. Depth is linear view space distance along +Z in scene units, float32, 0 means sky. Normals are world space unit vectors. Images are float32, linear, range 0 to 1, shape `[C, H, W]` on the GPU.

**Sequence on disk.**
```
data/seq/<scene>/<trajectory>/
  intrinsics.json      fx fy cx cy width height near far
  poses.npy            [T, 4, 4]
  depth/00000.npy      float32 [H, W]
  normal/00000.npy     float32 [3, H, W]
  basecolor/ roughness/ metallic/   same pattern
  fd/                  PNGs in FrameDiffuser conventions (see docs/CONVENTIONS.md)
```

**Functions.**
```
G   render(scene, pose, K) -> GBuffer
G   reproject(prev_out, gb_prev, gb_cur, pose_prev, pose_cur, K) -> WarpResult
        WarpResult: warped, valid, reason, motion, depth_grad, spec_risk
G   frame_features(warp_result, pose_prev, pose_cur, state) -> Tensor[F]
D   diffuse(gb, prev_out, start=None, n_steps=10, seed=0, aligned_prev=None) -> image
E   Controller.step(features, state) -> n_steps
E   evaluate(method_config, sequence) -> run directory
```

The feature vector's names and order are defined by Track E in `docs/INTERFACES.md` and implemented by Track G.

---

## 5. The scoreboard

This is what makes free experimentation safe. Everyone can try anything. An idea counts only when it wins here.

**Standard benchmark.** `scripts/bench_standard.py`, owned by Track E, frozen after Sprint 1.
- One scene, three trajectories (slow forward, fast turn, static), 150 frames each.
- Closed loop: every method feeds on its own previous output.
- Same seed for a given frame across every method.
- Reports LPIPS, PSNR and SSIM against the 10 step baseline, flicker, mean steps, and frame time.
- Two quality thresholds on every result: delta 0.126 (primary) and 0.063 (strict).

**Rules.**
1. All latency numbers that go in the report come from **one card**: Person 1's 3070, plugged in, performance mode, 20 warm up frames dropped. Other cards are for throughput only. Their timings never get mixed in.
2. A difference smaller than the seed noise floor is not a difference.
3. Results are shared as small files: `results/<person>/<run_id>.json`, one file per run, committed by pull request. Heavy outputs stay local or on a shared drive. `runs/` is never committed.
4. Thresholds are fixed before held out trajectories are looked at.

---

## 6. Core work and free work

Every sprint, each person has **core work** (below, must land on `main`) and **free work** (their own ideas).

**Free work rules.**
- Lives on a branch named `exp/<name>/<idea>`.
- Time box: three working days. Then a half page note in `docs/explorations/<idea>.md`: what was tried, the scoreboard numbers, keep or drop.
- **Negative results get written up too.** A documented dead end is useful for the report and stops someone else repeating it.
- Promotion to `main` needs: a scoreboard run that beats current `main` on latency or quality or flicker without losing on the others by more than the noise floor, plus one review.
- Free work never changes an interface. If an idea needs an interface change, raise it at the sync.
- Core work comes first. If core is late, free work pauses.

**Idea menus.** These are starting points. Your own ideas are just as welcome.

*Track G*
- Compute per pixel motion vectors analytically inside the rasterizer and compare with depth based reprojection.
- Bidirectional consistency check (forward and backward reprojection must agree) as a stricter validity test.
- Dilate the invalid mask along depth edges: does a safety margin reduce seams?
- Hierarchical z or coarse tile rejection in the rasterizer.
- Tile size and binning strategy study.
- Tile level validity maps for a spatial version.
- Stereo: reuse for the second eye by reprojecting across the eye baseline.

*Track D*
- Pixel space warp versus latent space warp.
- Reuse the conditioning latent as the start latent, so the warp start costs no extra VAE encode.
- Tiny VAE decoder to cut the 235 ms decode.
- Region anchoring: at every step, overwrite valid regions with the re-noised warped latent and let the model work only on invalid regions.
- Warp the irradiance channel as well as the previous frame.
- Different schedulers for starting mid schedule.
- Few step LoRA baseline, if it loads beside ControlLoRA.
- Crop and refine: extra steps only on a padded crop around invalid tiles.

*Track E*
- Other oracle definitions: PSNR based, temporal, region masked.
- Per tile oracle: how much headroom would spatial allocation have?
- Feature engineering beyond the base vector.
- Controller families: thresholds, trees, small MLP, smoothed features, GRU.
- Drift guard policies: when to force a full refresh.
- Cost aware controller that takes a time budget.

---

## 7. Gates are team decisions

All three look at the evidence. Nobody's Claude Code decides a gate.

| Gate | Question | Evidence from |
|---|---|---|
| 0 | Do our G-buffers give plausible output? Does the model use our inputs at all? | D |
| 1 | Does the CUDA rasterizer match the Blender reference? | G |
| 2 | Does the CUDA reprojection match the PyTorch reference and the exactness tests? | G |
| 3 | Does warp start beat few step from noise at equal steps? (If not, the contribution is gone.) | D runs, E measures |
| 4 | Does geometry predict the oracle step count? | E |
| 5 | Do learned controllers beat the simple rule? | E |

If Gate 3 fails, stop and meet the same day. `PLAN.md` Section 5 has the pivot.

---

## 8. Sprints

About one week each. No calendar dates are set here because the submission date is not fixed in this file. Once it is known, apply the cut order in `PLAN.md` Section 6 before starting.

### Sprint 0: onboarding (2 days, everyone)
- Clone, build the environment, run `scripts/smoke_test.py`.
- Record your card, VRAM, seconds per frame in `docs/HARDWARE.md`.
- **Person 3: report your card's VRAM.** fp16 inference needs 4.95 GB. With 6 GB you can run everything. With 4 GB you cannot run the diffusion model, which is fine for Track G.
- Read `PLAN.md`, this file, `docs/CONVENTIONS.md`, `docs/GATES.md`.
- Agree on `docs/INTERFACES.md` version 1.

### Sprint 1: foundations
| Track | Core work | Done when |
|---|---|---|
| G | `camera.py` with the nine trajectories (deliver in the first two days, others need the poses). Rasterizer: vertex transform, near plane clipping, back face culling, tile binning, edge function raster with z-buffer. | Unit tests pass: single triangle, overlapping triangles, near plane crossing, back facing |
| D | `fd_wrapper.py` with GPU tensors in and out, no file I/O. PyTorch reference `reproject`. Baselines: 10 steps, and k steps from noise for k in 2, 4, 6, 8. | Baselines run closed loop on the standard pack with shared seeds |
| E | `metrics.py`, `flicker.py`, results file format, `bench_standard.py`. Reproduce the Phase 0 noise floor independently. Oracle harness skeleton. | Noise floor reproduced within tolerance on a second card |

### Sprint 2: the method, and Gate 3
| Track | Core work | Done when |
|---|---|---|
| G | Attribute interpolation, textures, G-buffer export in FrameDiffuser conventions. Blender comparison. Start `reproject.cu`. | Gate 1 |
| D | Warp start denoising. Ablations: aligned versus unaligned conditioning, pixel versus latent warp. Few step LoRA baseline attempt (half a day cap). | Warp start runs on all three benchmark trajectories |
| E | Frame features in Python from the reference `WarpResult`. Run the full Gate 3 comparison. | Gate 3 evidence written |

**Gate 3 meeting.**

### Sprint 3: the oracle, and Gate 4
| Track | Core work | Done when |
|---|---|---|
| G | Finish `reproject.cu` and `reduce.cu`. Match the PyTorch reference. Regenerate the sequence pack from the CUDA rasterizer. | Gates 1 and 2. Pack regenerated. |
| D | Cut fixed cost: latent reuse, tiny VAE, `channels_last`, `torch.compile`. Drift guard. | Stage breakdown table before and after |
| E | Oracle labelling. **Shard across all capable cards, one trajectory per card per night.** Analysis: step distribution, feature correlations, the oracle over time figure. Rule controller and feedback only controller. | Gate 4 evidence written |

**Gate 4 meeting.**

### Sprint 4: controllers and kernels
| Track | Core work | Done when |
|---|---|---|
| G | Kernel study: occupancy, memory versus compute bound, tile size, fused versus separate validity passes. CUDA streams overlap with D. | One before and after table per kernel |
| D | Closed loop harness with E. Deadline guard. Streams overlap with G. | Controllers run closed loop end to end |
| E | Learned controllers in order of complexity, stop when the next one stops helping. Closed loop relabelling, two rounds. | Gate 5 |

### Sprint 5: freeze and evaluate
- Freeze thresholds and models. Tag the commit.
- E runs the held out evaluation. All cards contribute nights. Timing reruns happen on Person 1's card only.
- D makes the latency breakdown and failure gallery. G makes the kernel tables and the geometry figures.
- Each owner writes their own sections of the report.

---

## 9. Working agreement

- **Branches.** `main` is protected: pull request plus one review. Core work on `track/<g|d|e>/<topic>`. Free work on `exp/<name>/<idea>`.
- **CODEOWNERS** matches Section 2. The owner reviews changes in their directories.
- **Syncs.** Two short calls a week. Each person: what landed, what is blocked, scoreboard changes. Integration onto `main` at least once a week.
- **Claude Code.** Each person runs their own. Give it `PLAN.md`, this file, and the kickoff prompt for your track (Section 10). Its rules are in `PLAN.md` Section 0. The important ones: no invented numbers, stop at gates, do not edit another track's directory without a pull request to its owner.
- **Credit.** Keep `docs/CONTRIBUTIONS.md` updated as you go. Agree on author order, or the rule for deciding it, before Sprint 2. It is much harder to settle later.
- **Assets and weights are never committed.** They are fetched by script. Check licences before any render goes in a public document.

---

## 10. Kickoff prompts

Paste the one for your track into your own Claude Code after cloning.

**Track G**
```
Read PLAN.md, TEAM_PLAN.md, docs/INTERFACES.md and docs/CONVENTIONS.md. I own Track G
(geometry and kernels): src/wpr/raster and src/wpr/reproject. Follow PLAN.md Section 0.
Start Sprint 1 core work for Track G from TEAM_PLAN.md Section 8. Deliver camera.py and
the nine trajectories first, since the other tracks need the poses. Then the rasterizer
kernels, tests before kernels. Do not touch src/wpr/diffusion, eval or control. Report
my GPU and VRAM into docs/HARDWARE.md first. Stop and show me evidence at Gate 1.
```

**Track D**
```
Read PLAN.md, TEAM_PLAN.md, docs/INTERFACES.md, docs/CONVENTIONS.md and docs/GATES.md.
I own Track D (diffusion pipeline): src/wpr/diffusion. Follow PLAN.md Section 0. Start
Sprint 1 core work for Track D: fd_wrapper.py with GPU tensors only, the PyTorch
reference reproject() behind the interface in docs/INTERFACES.md, and the from-noise
baselines run closed loop on the standard sequence pack with one shared seed per frame.
fp16 only. Do not touch raster, reproject kernels, eval or control.
```

**Track E**
```
Read PLAN.md, TEAM_PLAN.md, docs/INTERFACES.md and docs/GATES.md. I own Track E
(evaluation and control): src/wpr/eval and src/wpr/control. Follow PLAN.md Section 0.
Start Sprint 1 core work for Track E: metrics.py, flicker.py, the results/<person>/
file format, scripts/bench_standard.py, and an independent reproduction of the Phase 0
seed noise floor on my card. Report every result at both delta 0.126 and delta 0.063.
Then the oracle harness skeleton. Do not touch raster, reproject or diffusion code.
```
