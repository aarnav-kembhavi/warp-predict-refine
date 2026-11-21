NOVELTY: partial overlap (DAGS, arXiv 2610.02567, is closest; snippets only, no paper read in full; `docs/NOVELTY_GTAA.md`)
G-K1: pass (max abs 1.8e-7, mask identical on 894 real pairs, 7.7x faster at 512x512; `runs/2026-11-21_032150_kernel_gate`)
G-K2: pass (2.4e-7 vs `gtaa_ref.py`; same run)
G-M1: FAIL (interior: fail, exterior: fail). (a) flicker reduction below plain TAA (0.48 vs 0.84 interior, 0.69 vs 0.84 exterior); (b) "passes" only through LPIPS map leakage (pixel error is 0 for both); (c) passes; (d) valid. `docs/MOVE1_RESULTS.md`
G-M2: pass, speedup 1.40x on the UNet stage in the pipeline (1.39x in a second measurement; thin margin, run to run noise about 10%); LPIPS vs eager 2e-5. Almost all of it is merging the LoRA; torch.compile alone is 0.98x. TensorRT not tried.
G-G1: fails (RGB<->X: albedo x smooth shading explains 0.78 to 0.81 < 0.90; fine scale shading holds 0.10 to 0.14 of flicker < 0.50; most of the flicker is in the residual)
TOTAL SPEEDUP vs B0: 4.75x (B0 2384.4 ms p50 -> 501.6 ms, same run `runs/2026-11-21_044839_move1_latency`). Stage breakdown of the full stack (instrumented medians, ms): UNet 392.8, ControlNet 133.2, TAESD-ft decode 24.7, TAESD encode 18.1, scheduler 7.2, GTAA CUDA 1.3, g-buffer 1.3, noise 0.2. B0: UNet 1829.1, ControlNet 441.8, VAE decode 235.0, VAE encode 111.3, scheduler 31.2.
VAST SPEND: $0 of "<CAP>" (the cap in the brief was never filled in; I treated it as 0 and created no instance)

## What exists now (branch exp/cuda-kernels; other branches: see below)
- First .cu files in the repo: `kernels/reproject.cu`, `kernels/gtaa.cu`, `kernels/geom.cuh`, tests `tests/test_kernels.py`, `kernels/BENCH.md`. Draft rasterizer `kernels/raster.cu` on `exp/cuda-raster-draft` (DRAFT, depth matches Blender to 1e-6, Phase 1 criteria met on some views only, no near plane clipping, no textures).
- Preregistration commit 7ea39d1 (before any run). Results: `docs/MOVE1_RESULTS.md`, `docs/MOVE2_RESULTS.md`, `docs/CLAIMS.md` section G, `docs/SESSION_LOG.md` (decisions), `docs/COURSE_STATUS.md` (updated).

## Blocked / not done
- TensorRT and torch_tensorrt (not needed once G-M2 passed; `scripts/trt_unet.py` written, never run).
- Kernel study is measured but not profiled: no Nsight, no occupancy or tile size sweep, no streams. The claim in BENCH.md that fp64 geometry dominates the kernel time is a hypothesis.
- Move 2 used RGB<->X only; DiffusionRenderer and AlayaRenderer were not tried. The normal convention given to RGB<->X is assumed, irradiance omitted, 30 steps not 50.
- Novelty check read search snippets only.
- Branches: all work was committed on `exp/cuda-kernels` (switching branches mid-run was costly). `exp/move1-systems` and `exp/move2-generality` were moved to the same commit; `exp/cuda-raster-draft` holds the rasterizer on top of it. Nothing pushed, main untouched.
- Windows free memory dropped below 4 GB once (WSL page cache, 1.3 GB free); I dropped the WSL page cache (`echo 3 > /proc/sys/vm/drop_caches` as root) and it recovered; no job died.

## Decided without asking (details in SESSION_LOG.md)
Treat the Vast cap as 0; use nvcc 12.1 from the `gs` env; float64 geometry in the kernels; run the Move 1 quality eval locally (not Kaggle); same-history protocol with per chain 8 bit accumulation; G-M1 aggregation by median over frames; (d) tested per frame on (a) and (c); G-G1 aggregation at least 2 of 3 trajectories; accelerated UNet = merged LoRA + channels_last + compile reduce-overhead, chosen from in-pipeline timing after the isolated timing misled; RGB<->X at 30 steps; patch one import in the RGB<->X pipeline instead of pinning old diffusers.

## The three most important things for the humans
1. Decide what the paper says about GTAA: the specified method loses to plain TAA on flicker, so it is a negative result, and the closest prior work (DAGS) should be read in full before any novelty claim. Also decide whether G-M2's thin margin (1.39 to 1.40x, noise ~10%) is acceptable or whether to try TensorRT.
2. Track G and the PAGP examiner: look at the kernels and the rasterizer draft, replace or adopt them, run Nsight Compute on `reproject.cu` / `gtaa.cu` (the kernel study needs real counters), add near plane clipping and texture sampling to the rasterizer, and ask the examiner whether this meets the bar.
3. Before quoting the Move 2 result (G-G1 fails): verify RGB<->X's normal convention and try with irradiance, and decide whether "fails" is a statement about RGB<->X or about our decomposition (which assumes the output stays close to the supplied albedo). The gates are yours to sign; I signed nothing.
