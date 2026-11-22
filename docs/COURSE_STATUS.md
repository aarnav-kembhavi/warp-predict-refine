# COURSE_STATUS.md: course deliverables, what exists and who owns what (refreshed 2026-11-20, tag results-v1)

Re-read from the repository on 2026-11-20 (branches `main`, `exp/noise-transport`, `exp/measurement-v2`,
`origin/track/e/core-evaluation-control`). Report only: no other track's work was done here and no `.cu` file was written. Checked: `git ls-files` on every local and remote branch lists no `.cu` file.
Owners from TEAM_PLAN.md Section 2: **G** = Person 3 (geometry and kernels), **D** = Person 1
(diffusion pipeline), **E** = Person 2 (evaluation and control).

## CGVR (CS373IA): main deliverable is the CUDA rasterizer (PLAN.md Phase 1)

| Deliverable | Status | Where | Owner |
|---|---|---|---|
| Camera model: intrinsics, look-at, projection, (un)projection | **Exists** | `src/wpr/raster/camera.py`, `tests/test_camera.py` | G (written by D in Phase 0) |
| Nine scripted trajectories, 300 frames each | **Partial**: slow_forward, fast_turn, static only, 150 frames | `camera.py`, `scripts/make_poses.py` | G |
| `scene.py` glTF loader into GPU arrays | **Missing** | | G |
| Vertex stage, near plane clipping, back face culling (`.cu`) | **Missing** | no `.cu` file in any branch | G |
| Binning: count pass, prefix sum, fill pass | **Missing** | | G |
| Tile raster: edge functions, perspective correct barycentrics, z-buffer, attribute interpolation, bilinear texture lookup | **Missing** | | G |
| G-buffer output in FrameDiffuser conventions | **Exists for Blender G-buffers** (`gbuffer_io.py`, conventions verified, `docs/CONVENTIONS.md`); not yet fed by a rasterizer | `src/wpr/raster/gbuffer_io.py`, `tests/test_gbuffer_io.py` | G |
| Rasterizer unit tests (single triangle, overlap, near plane crossing, back facing) | **Missing** (existing tests cover camera, G-buffer I/O, reprojection, metrics, references, noise transport: `tests/`) | | G |
| Blender reference check (IoU > 0.995, depth error, normal error) and Gate 1 | **Missing** (the Blender side exists: `scripts/blender_export_gbuffer.py`, unprojection check in each pack's `meta.json`) | | G |
| Reprojection and validity (disocclusion) | **PyTorch reference exists**, 6 of 6 analytic tests pass; CUDA kernel missing | `src/wpr/reproject/reproject.py`, `tests/test_reproject.py` | G (reference written by D) |
| Disocclusion analysis and geometry figures | **Partial**: validity reason codes and per frame fractions are logged in every Gate 3 / oracle run; no figure yet | `runs/*gate3*`, `runs/*m2_oracle*` | G figures, E data |
| Report sections: viewing pipeline, projection, clipping, visible surface detection, raster algorithms, disocclusion | **Missing** | | G (with D for viewing and projection) |

## PAGP (CS372IA): kernels plus profiling (PLAN.md Phases 1, 2, 6)

| Deliverable | Status | Where | Owner |
|---|---|---|---|
| Hand written CUDA kernels (raster, binning, prefix sum) | **Missing** | | G |
| `reproject.cu` matching the PyTorch reference, and Gate 2 | **Missing** | | G |
| `reduce.cu` (per frame feature reductions) | **Missing** (features computed in PyTorch: `src/wpr/eval/references.py`, Track E's `src/wpr/eval/features.py` on their branch) | | G |
| Kernel study: occupancy, memory vs compute bound, tile size, coalescing, fused vs separate validity passes | **Missing** (no kernels to study) | | G |
| CUDA streams: raster / reproject on a second stream during denoising | **Missing** | | G with D |
| Profiling of the diffusion pipeline, stage breakdown (where the time goes, fp16 vs fp32) | **Exists for 10 steps** | `docs/RESULTS.md` Phase 0, `scripts/profile_baseline.py`, `runs/2026-11-11_223117_p0_hillside_sponza_fp16_profile` | D |
| Stage breakdown stacked bars for N = 10 and N = 3 | **Exists** (B0 and 7 k = 3 paths; B0 re-checked) | `docs/m2/stage_breakdown_3070.png`, `runs/2026-11-19_032344_m2_speed_fast_turn`, `runs/2026-11-19_041756_m2_speed_b0check_fast_turn` | D |
| Pipeline optimisations each measured alone (fp16, channels_last, SDPA, torch.compile, tiny VAE, latent reuse) | **Partial**: fp16 vs fp32 measured; tiny VAE and latent reuse measured this session (Step 4); channels_last, SDPA, torch.compile not measured | | D |
| Latency model t(N) = t_fixed + N t_step checked against measurements | **Partial**: fitted in Phase 0 for 10 steps (t_fixed 347 ms, t_step 230 ms, fp16); not yet checked at other N | `docs/RESULTS.md` | D |
| Amdahl analysis | **Missing** (needs the N = 3 breakdown) | | D |
| Report sections: kernels, binning and prefix sums, streams, fusion, profiling, Amdahl | **Missing** | | G (kernels), D (profiling) |

## Shared items

| Item | Status | Owner |
|---|---|---|
| Ask the PAGP examiner whether a tile rasterizer, a reprojection kernel and a profiling study meet the bar (PLAN.md open question 1) | Not recorded anywhere in the repo | everyone |
| `docs/INTERFACES.md` v1 agreed (OpenCV camera there, OpenGL in Phase 0 code) | Draft; Track E edited the feature section on their branch | G and E |
| `docs/HARDWARE.md` entries for Persons 2 and 3 | Only Person 1's card recorded (Person 2 "to confirm", Person 3 "to report") | E, G |
| CODEOWNERS handles for Persons 2 and 3 | Placeholder | Person 1 |

## Reading

The ML side (Tracks D and E) has far more evidence than the course side. **Every CGVR core item and
every PAGP kernel item belongs to Track G and none of it exists in the repository yet.** Without a
rasterizer and at least the reprojection kernel, neither course's core deliverable can be submitted,
whatever the research result. This is the most urgent team item, independent of the paper.

## Added in measurement-v2 (what the evaluation track now has, for the report)

| Item | Status | Where | Owner |
|---|---|---|---|
| Same-history evaluation protocol (seed floor, R_k, FREEZE and BLUR validity) | **Exists** | `src/wpr/eval/references.py`, `docs/EVAL_PROTOCOL.md`, `tests/test_references.py` | E (written on D's branch) |
| Oracle step-count study, indoor and outdoor, with bootstrap CIs and a preregistered replication | **Exists** | `docs/CLAIMS.md`, `runs/kaggle/m2-oracle-*` | E |
| Per-frame feature reductions | Exist in PyTorch (`references.frame_features`); Track E's `src/wpr/eval/features.py` is only on `origin/track/e/core-evaluation-control`, not merged. Per-frame controllers (`tests/test_controllers.py` on that branch) were not evaluated against the measurement-v2 ruler | E |
| Analysis paper draft | **Draft** (red TODOs for related work, missing figures) | `paper/main.tex`, `docs/PAPER_OUTLINE.md` | D with E |
| Evidence freeze | Tag `results-v1`; pull request to `main` open, not merged | GitHub | D |

## Owners: open actions

- **G (Person 3):** everything under CGVR and PAGP kernels above; nothing exists. Also the `HARDWARE.md` row.
- **D (Person 1):** channels_last, SDPA, torch.compile, t(N) check at other N, Amdahl write-up (the N = 3 breakdown it needs now exists).
- **E (Person 2):** merge or retire the Track E branch, `HARDWARE.md` row, commit the Track E runs that were taken on their word.
- **Everyone:** ask the PAGP examiner about the tile rasterizer and kernel scope; the answer is not in the repository.

## Update 2026-11-21 (Salvage run, branch exp/cuda-kernels): first CUDA kernels exist

| Deliverable | Status | Where |
|---|---|---|
| `reproject.cu` matching the PyTorch reference (PAGP) | **Exists, G-K1 passes** (1.8e-7, mask identical on 894 real pairs) | `kernels/reproject.cu`, `kernels/geom.cuh`, `tests/test_kernels.py`, `runs/2026-11-21_032150_kernel_gate` |
| Fused reprojection + clamp + blend kernel (GTAA), unfused variant, no shared memory variant | **Exists, G-K2 passes** | `kernels/gtaa.cu` |
| Kernel study material: coalescing, shared memory tile, fusion, double precision geometry, speeds at 512 and 1080p | **Partial**: measured, not profiled (no Nsight run, no occupancy or tile size sweep, no streams) | `kernels/BENCH.md` |
| Rasterizer (vertex stage, binning, tile raster) | **DRAFT only** on branch `exp/cuda-raster-draft` (not merged, not final): vertex stage, count/scan/fill binning, 16x16 tile raster, perspective correct depth/normals, constant per material colour. Depth matches Blender to about 1e-6 relative; Phase 1 criteria met on some views only (IoU > 0.995 on 8 of 10, depth on 7 of 10, normals on 5 of 10). No near plane clipping, no textures, no normal maps. Details in `docs/RASTER_DRAFT.md` on that branch. Track G owns the real one. | `exp/cuda-raster-draft` |
| Pipeline profiling and Amdahl for N = 3 | Stage breakdown with the full stack now exists (UNet 68%, ControlNet 23%) | `docs/MOVE1_RESULTS.md` |

The kernels were written by Claude Code on Track D's machine to have something real in both courses; Track G may own or replace them. They are the reprojection/validity part only.

## Update 2026-11-21 (Closeout run, branch exp/closeout and exp/cuda-raster-draft)

| Deliverable | Status | Where |
|---|---|---|
| Kernel study (PAGP): coalescing, shared memory, fusion, fp32 vs fp64, bandwidth | **Measured, no profiler counters**: Nsight Compute could not read the GPU counters in WSL2 (ERR_NVGPUCTRPERM; needs a Windows driver setting and administrator rights). Event timing and effective bandwidth instead; the fp64-bound hypothesis was confirmed by an fp32 variant (4.9x to 6.4x faster). To finish: run `ncu` on a machine where counters are allowed (Track G's machine or after enabling the setting) with `scripts/ncu_target.py ncu`. | `kernels/NSIGHT.md`, `kernels/BENCH.md` |
| TensorRT / pipeline optimisation (PAGP) | **Done**: UNet + ControlNet fp16 engines, full stack 380.5 ms vs 2424.4 ms (6.35x, 95% CI over 5 runs) | `docs/MOVE1_RESULTS.md` section 7 |
| Rasterizer (CGVR) | **Draft meets the preregistered G-R1** on the 10 development views (IoU 10/10, depth 9/10, normals 10/10) after near-plane clipping and tangent space normal mapping; still a draft: one scene, mesh from a one-off Blender export, albedo constant per material (no texture sampling), no streams or profiling, flat per-triangle tangents. 12 other views: IoU 12/12, depth 8/12, normals 11/12. **Track G owns the final version**; the branch must not be presented as final. | branch `exp/cuda-raster-draft`, `docs/RASTER_DRAFT.md` on it |
| Report sections: kernels, profiling, fusion, Amdahl | Material exists (stage breakdown with UNet about two thirds, kernel variants); Amdahl write-up still to be written by D | `docs/MOVE1_RESULTS.md`, `kernels/*.md` |
