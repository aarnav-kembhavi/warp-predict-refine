# kernels/BENCH.md: reprojection and GTAA kernels (G-K1, G-K2)

Run `runs/2026-11-21_032150_kernel_gate` (script `scripts/kernel_gate.py`, commit in `commit.txt` of the run). RTX 3070 Laptop 8 GB,
WSL2, torch 2.5.1+cu121, nvcc 12.1 (`scripts/wsl_cuda_env.sh`), build flags `-O3 --fmad=false`. Nothing else ran on the GPU.
Timing: 20 warm-up calls, then 200 timed calls with CUDA events, p50 / p95 in ms, fp32 images, `[3,H,W]` planar.
1080p inputs are the Bistro interior slow_forward frame 20 resized (nearest) to 1920x1080 with the intrinsics scaled; content-independent
timing, but the resized buffers are not a real 1080p render.

## Correctness (894 real Bistro frame pairs: 3 interior + 3 exterior trajectories, 149 pairs each)

| Gate | Quantity | Result | Threshold |
|---|---|---|---|
| G-K1 | max abs error of the warped image vs `reproject.py` | 1.79e-07 | <= 1e-4 |
| G-K1 | validity mask agreement, worst pair / mean | 1.0 / 1.0 (0 differing pixels in 894 pairs) | >= 0.999 |
| G-K2 | max abs error of fused GTAA vs `gtaa_ref.py` (alpha 0.1, stand-in inputs) | 2.38e-07 | <= 1e-3 |

Development history (not hidden): the first full run, `runs/2026-11-21_031655_kernel_gate`, had a 1-pixel validity flip on 2 pairs
(exterior fast_turn frames 39 and 43, pixel (297,101)) which gave a GTAA max abs error of 0.097 on those pairs. Cause: the kernel kept the relative depth
tolerance 0.02 as float32, the reference compares it in float64. Fixed in `kernels/geom.cuh`, re-run gave the numbers above.
Inputs to GTAA in this test are stand-ins (display-encoded base colour, with noise for the current frame), see the script header.

## Speed (ms, p50 / p95)

| | 512x512 | 1920x1080 |
|---|---|---|
| `reproject()` PyTorch reference (also computes depth_grad, spec_risk, grid, which the kernel does not) | 6.74 / 7.20 | 26.70 / 36.06 |
| `reproject.cu` | 0.877 / 0.911 | 2.748 / 2.799 |
| GTAA PyTorch reference (reference reproject + clamp + blend) | 7.63 / 8.06 | 31.63 / 32.06 |
| `gtaa.cu` fused, shared-memory tile | 0.781 / 0.821 | 2.474 / 2.529 |
| `gtaa.cu` fused, no shared memory (9 global reads) | 0.786 / 0.812 | 2.472 / 2.548 |
| reproject kernel + separate resolve kernel (unfused) | 0.925 / 0.962 | 2.931 / 2.968 |

Speedup over the PyTorch reference (p50): reproject 7.7x at 512, 9.7x at 1080p; GTAA 9.8x at 512, 12.8x at 1080p.
Fused over unfused: 1.18x at both sizes. The PyTorch reference does extra outputs, so the reproject ratio is not a like-for-like kernel comparison.

## Design choices (material for the kernel study)

- **Layout / coalescing.** Images are planar `[C,H,W]` as in the pipeline; a block is 32x8 so a warp covers 32 consecutive x of one row and every
  per-pixel read and write (depth, normals, base colour, current frame, output) is a fully coalesced 128 byte line. The history gather is data dependent
  (bilinear at the reprojected position); for small camera motion neighbouring threads hit neighbouring addresses, so it is mostly coalesced too. Reads go through `__ldg` (read-only cache).
- **Shared memory.** The fused GTAA kernel loads a (8+2) x (32+2) tile of the current frame's YCoCg once per block (3 floats x 340 = 4.0 KB per block) so the 3x3 clamp
  reads shared memory instead of 9 global reads. Measured: no gain (0.781 vs 0.786 ms at 512; 2.474 vs 2.472 ms at 1080p). Likely reasons, **not profiled** (no Nsight run was made): the 3x3 neighbours are already served by L1,
  and the kernel is limited by something else.
- **Float64 geometry.** To match the float64 reference to 1e-7 the back projection, the matrix product and the test thresholds run in double. The RTX 3070 has 1/64 rate double precision,
  so the per-pixel geometry is probably the dominant cost (hypothesis, not measured; the fp32-geometry variant was not built, so its error and speed are unknown).
- **Fusion.** The fused kernel avoids writing and re-reading the warped image (3 floats per pixel written + read) and one launch: 1.18x. The mask is written once as uint8.
- **Bit-matching the reference.** `--fmad=false`, explicit `__fmul_rn/__fadd_rn` and torch's `grid_sample` operation order (border clamp, weights from `floor`) are used so the kernel
  and the reference agree on the validity thresholds; this cost nothing measurable and removed the single-pixel flips.
- **Not done:** streams overlap with denoising (see PLAN.md Phase 6), occupancy sweep, tile size sweep, Nsight Compute counters.

## UNet timing gap, saved run (Closeout step 1)

Run `runs/2026-11-21_133834_unet_diag` (`scripts/unet_diag.py`, local RTX 3070, fp16 eager, unmerged LoRA, one captured real input). Replaces the unlogged console numbers quoted in `docs/MOVE1_RESULTS.md` section 3.

| measurement | ms |
|---|---|
| UNet forward, isolated, back to back (200 calls, CUDA events) p50 | 92.0 (before the pipeline loop), 91.1 (after) |
| UNet forward, isolated, synchronised after every call, p50 | 104.8 |
| UNet forward inside `denoise` (CUDA events around the call), p50 | 133.5 |
| `unet` stage of the stage timer, summed over 3 steps, p50 (two repeats) | 573.0, 576.0 (about 191 per step) |

Same ordering as the first (unsaved) diagnosis (79 / 96 / 131 ms isolated / synchronised / in pipeline), with the absolute values about 10% higher in this run: run to run drift of the laptop GPU, the same size as the G-M2 noise. The gap between an isolated call and the in-pipeline stage is real in both: the eager pipeline loses time to host-side launch and synchronisation, which CUDA graphs remove.

## Kernel study variants (Closeout step 4)

Full table, method and caveats in `kernels/NSIGHT.md`; run `runs/2026-11-21_141916_kernel_variants`. ncu was not usable (ERR_NVGPUCTRPERM), the fp64 hypothesis was tested directly instead and is confirmed (fp32 geometry: 4.9x faster at 512x512, 6.4x at 1080p; accuracy cost 3.9e-5 for the warp, 0.09 for the bit matched GTAA gate).
Coalesced vs naive mapping (fp32): 0.100 vs 0.272 ms (512), 0.528 vs 2.106 ms (1080); shared memory tile vs none: no gain; fused vs unfused GTAA (fp64): 1.20x (512), 1.23x (1080).
