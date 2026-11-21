G-G1R (i) no irradiance: fails with valid inputs (M1 0.78 to 0.81, S_high flicker share 0.10 to 0.15; `runs/2026-11-21_155952_gate_a_demod_rgbx_c1`)
G-G1R (ii) with irradiance: fails with valid inputs (M1 0.75 to 0.79, S_high 0.13 to 0.19; `runs/2026-11-21_180657_gate_a_demod_rgbx_c2`)
EXPLORATORY albedo gap: M1 with RGB<->X's own predicted albedo minus M1 with the supplied albedo = +0.074 (i), +0.106 (ii); flicker moves into low-frequency shading, S_high stays 0.13 to 0.25 (not a gate)
TENSORRT: full stack 380.5 ms p50 [95% CI 379.7, 383.6], 6.35x vs B0 [6.32, 6.40] (B0 2424.4 ms [2412.5, 2431.2]); LPIPS vs fp16 eager 3.4e-4 (valid); 5 repeats
G-M2 recomputed with CI: UNet stage speedup 1.395x [1.379, 1.402] (compile stack, LPIPS 2.4e-5); TensorRT UNet stage 1.82x [1.80, 1.83]
NSIGHT: fallback (ncu blocked in WSL2: ERR_NVGPUCTRPERM); fp64 hypothesis CONFIRMED by experiment (fp32 geometry 4.9x to 6.4x faster; fp64 variants compute-bound at 17 to 26% of the measured 421 GB/s, fp32 variants bandwidth-bound); no counter data (occupancy, stalls, instruction mix NOT measured)
G-R1: pass on the 10 gate views (IoU 10/10, depth 9/10, normals 10/10) but it is a development-set pass; 12 other views: 12/12, 8/12, 11/12; rasterizer is still a draft (Track G owns the final one)
DAGS: read in full from the arXiv HTML (PDF text not extractable); partial overlap unchanged

## What changed against run 1
- Move 2 is now a clean negative for the FrameDiffuser flicker finding on RGB<->X: the "assumed normal convention" confound did not exist (official model's own prediction gives diag(1,-1,-1), what run 1 used), and adding irradiance did not help. Final wording: fails with valid inputs. The exploratory test says part of the miss is the model leaving the supplied albedo (gap +0.07 to +0.11), but the extra flicker lands in low-frequency shading, not fine-scale shading.
- Speed: the compile stack is 4.74x [4.72, 4.77] (run 1: 4.75x), the TensorRT stack 6.35x. Whole stack numbers are medians of 5 repeats; the G-M2 margin worry of run 1 is gone (CI 1.38 to 1.40).
- The mean data fact worth knowing: the roughness channel of our packs is constant (0.741), so roughness carries no information in any run.

## Blocked / not done
- Nsight Compute counters (needs a Windows driver setting and administrator rights; not changed by me). `scripts/ncu_target.py ncu` is ready to run on a machine where counters work.
- Kaggle GPU kernels `wpr-cl-c2-*` stayed QUEUED for 2+ hours; config (ii) was rendered locally instead. If they start later they are redundant.
- Albedo texture sampling in the rasterizer (not done); vertex tangent smoothing; the rasterizer was tuned on its own evaluation views.
- torch_tensorrt and ONNX Runtime TensorRT EP were not needed (plain TensorRT worked).

## Decided without asking (details in SESSION_LOG.md, Closeout section)
Normal-axis determination procedure and its accept rule (committed before it ran); RGB->X at 512 px; 30 steps; Blender irradiance settings (16 spp, denoised); local rendering for config (ii) after Kaggle stayed queued; PyTorch weights moved to CPU after installing TensorRT engines; normal-map resolution 1024 for the rasterizer; deleting only files I created when the disk filled.

## INCIDENT: disk
C: fell to 4.6 GB free and the WSL VHD got I/O errors (read-only filesystem) once. Recovered by deleting files I created and restarting WSL; nothing from earlier sessions was removed. `data/kaggle` holds about 20 GB of old dataset staging zips that look removable (I did not touch them). Free space is about 4 to 6 GB now: free more before the next large download.

## The three most important things for the humans
1. Free disk on C: (about 20 GB in `data/kaggle`, check what is still needed) before anything else runs; WSL is one large download away from failing again.
2. Decide the paper's second-model paragraph: "the flicker-in-fine-scale-shading finding holds for FrameDiffuser and was not found in RGB<->X (fails with valid inputs; exploratory: flicker is in low-frequency shading once its own albedo is used)". Check it on one more model or scene if the paper will claim generality. Also read AlayaRenderer-Flash and RGBX-Next fully before citing them.
3. Track G: take the CUDA kernels and the rasterizer (branch `exp/cuda-raster-draft`, G-R1 passes on the development views) as a starting point, run `ncu` where counters are enabled, add albedo texture sampling, and present them as theirs only after checking them. Tell the PAGP examiner about TensorRT (6.35x) and the kernel study.
