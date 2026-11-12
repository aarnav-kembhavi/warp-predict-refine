# NIGHT_LOG.md: unattended run, night of 2026-11-12

**Everything produced tonight is PROVISIONAL.** No gate is signed, nothing is made public, git history is not
rewritten, nothing is force pushed, no data is deleted. fp16 only. One shared seed per frame.
Hard stop for new GPU jobs: 09:00 local.

Entries are in time order. "Choice" = a decision made on the human's behalf, with the reason.

## 03:37 start

State when the overnight instructions arrived (from the earlier session the same night):
- Step 1 (decisions in GATES.md): **done** before the run (commit `6ff9f8c`).
- Step 2 (input sensitivity on Crytek Sponza): **done**. Table in GATES.md, run `runs/2026-11-12_030425_p0_input_sensitivity`.
- Step 3 (assets): licences read from the archives. Bistro (CC BY 4.0) is chosen; Intel Sponza is rejected (conflicting header). Details in `docs/ASSETS.md`. The Bistro exterior was OOM killed under the 8 GB WSL limit. The human approved raising it to 20 GB plus 8 GB swap earlier tonight. `.wslconfig` is edited, and `wsl --shutdown` is pending until the pack render finishes.
- Step 4: INTERFACES.md v1 draft written. Pack render running: Bistro interior slow_forward done (1462 MiB, unprojection check max rel err 2.4e-3, p99.9 2.4e-5); fast_turn and static in progress.
- Step 8: audit run (read only), README / LICENSE / THIRD_PARTY / .gitignore / smoke test / HARDWARE / CONTRIBUTIONS / explorations / results / CODEOWNERS draft written and committed. No GitHub repo yet.
- Free disk at start: C: 65.2 GB, WSL ext4 916 GB.

Choices:
- **Licence.** The human picked MIT in the question dialog earlier tonight (before the overnight run). LICENSE is MIT. It is still listed for confirmation in the morning report, as the overnight instructions ask.
- **Standard pack scene.** Bistro interior, because the plan's Phase 3 starts with an indoor scene with Hillside weights, and it is the scene that fits in RAM. Viewpoints were picked from four rendered candidates: slow_forward and fast_turn from (1.0, 1.85, -4.0) facing +X (bar area), static at (5.7, 1.85, 3.0) facing -Z (dining room).
- **Step 3 time cap.** The 60 minute cap is counted from 03:37, so until 04:37. If the exterior is not rendered by then, the outdoor check is skipped for tonight.

## 03:40 to 03:50: Step 5 code (no GPU)

Written (all PROVISIONAL, for the track owners to take over):
- `src/wpr/reproject/reproject.py`: PyTorch reference `reproject()` per INTERFACES v1. Tests in `tests/test_reproject.py`, 6 of 6 pass:
  - static camera: 100% valid, exact
  - translation: warped base colour vs rendered base colour PSNR above 35 dB on valid pixels, motion exactly 1.8 px
  - out of bounds strip width for a 10° turn, within 1 px of the analytic count
  - disocclusion behind an edge
  - sky
- `src/wpr/seqio.py`: loads an INTERFACES pack.
- `src/wpr/eval/metrics.py` (LPIPS, PSNR, SSIM, each also masked by valid / invalid), `src/wpr/eval/flicker.py`.
- `src/wpr/diffusion/warp_start.py`, `src/wpr/diffusion/methods.py`, `scripts/warp_start_checks.py`, `scripts/gate3_run.py`.

Choices:
- **Validity thresholds.** `tau_d = 0.02` relative depth on all 4 bilinear taps, `tau_n = 30°`, `tau_c = 0.08` (Euclidean, linear base colour). Picked by hand, not tuned. Rule 9 is respected because nothing has been tuned on any data.
- **Exactness test.** Runs with the colour test disabled (`tau_c = inf`). Otherwise the colour test would remove exactly the pixels the test is meant to check.
- **Fill for invalid pixels in the warp start image.** Current base colour (display encoded) times the median ratio luminance(warped) / luminance(base colour) over valid pixels. Reason: it gives the denoiser a plausible start at about the right brightness instead of stale or black pixels. The alternative (leaving the stale warped colour) was not tried.
- **Latent space warp.** The 8x8 average of the pixel sampling grid. Latent pixels whose 8x8 block is not fully valid start from z0 = 0 before noising.
- **Shared noise.** The initial noise now has its own per frame generator, separate from the VAE posterior sample. Otherwise the latent warp ablation (which does no VAE encode) would draw different noise from the other methods, breaking the shared seed rule. B0 therefore draws a different (equally distributed) noise sample than in Phase 0. The Phase 0 numbers are not affected.
- **Frame 0** is shared by every method: the B0 output from the frame 0 stand-in. Methods diverge from frame 1.
- **Timing.** The G-buffers of frames t-1 and t are moved to the GPU before the frame timer starts (they stand in for the rasterizer output). Warp methods include the PyTorch reference reprojection in their time. Frames 1 and 2 are excluded from the timing percentiles as warm up. This is not the full 20 warm up / 200 frame protocol, so the timings are indicative only.
- **Irradiance channel.** Left as in the baseline (unaligned) for every method. Warping it is a separate ablation that was not requested.

## 03:59 to 04:25: pack done, WSL restart, sanity checks

- **Standard pack done:** `data/seq/bistro_interior/{slow_forward,fast_turn,static}`, 150 frames each, **4.4 GB** in total (1462, 1463, 1479 MiB). Unprojection check: worst pixel relative error 2.4e-3, 1.2e-2 and 4.2e-4 per trajectory; p99.9 at most 5.8e-5. The fast turn worst case is isolated edge pixels.
- WSL restarted with 20 GB RAM / 8 GB swap (19 GiB visible). After the restart, systemd (PID 1) spins at about 100% of one CPU core and journald at about 20%. This was not investigated (out of scope). It costs one of 4 cores.
- **First attempt at the sanity checks failed:** the run went past 10 minutes and the GPU spilled into shared memory (8 GB used). Cause: the manual step loop in check (a3) ran without `torch.no_grad()`, so autograd kept every activation. Fixed by running all scripts in `torch.inference_mode()`. The failed attempt left `runs/2026-11-12_040229_warp_start_checks` with no results. It is kept, since no data is deleted tonight.
- A zombie `python` process (PID 367) from that attempt could not be killed. It holds no GPU memory (27 MiB used, 0%).
- **Sanity checks pass** (`runs/2026-11-12_041541_warp_start_checks`):
  - (a) N = 10 through the warp start path is **bit identical** to the baseline.
  - (a3) Restarting mid schedule from the baseline's own x_s matches the uninterrupted run: LPIPS 2.9e-5 / 2.2e-5 / 4.2e-5 / 3.4e-4 for N = 8 / 6 / 4 / 2, PSNR 52 to 63 dB. So the timestep bookkeeping and solver restart are right. Schedule: 999, 899, ..., 100.
  - (a2) Informative: N = 10 starting from add_noise(warped, t = 999) instead of pure noise is LPIPS 0.009 from the baseline.
  - (b) Static camera, N = 2, aligned, 11 frames: LPIPS of each output against its previous output is 0.017 to 0.031, mean **0.021** (seed floor 0.063). 99.32% of pixels are valid, which is every covered pixel (the rest is sky through the windows).
- **Private GitHub repo created and pushed** (04:31): `github.com/aarnav-kembhavi/warp-predict-refine`, visibility PRIVATE. Choice: pushed with the full history, which still contains the Crytek Sponza render in `b5994f1`. Reason: the repo is private, and removing it means rewriting history, which is forbidden tonight. It is on the morning decision list.
- `docs/PUBLIC_AUDIT.md` written (read only; nothing changed in the history).

## 04:25 to 04:37: Step 3 finished within the cap

- Bistro exterior rendered (30 frames). It needs more than 8 GB of RAM, which works after the WSL memory raise.
- 0C rerun and the new `docs/img/gate0_frames.png` (Bistro only); see GATES.md Part 3. Step 3 done at 04:35, within the 60 minute cap.
- Choice: the Gate 0 image covers interior (Hillside) and exterior (DowntownWest), one block each, with rows output / base colour / normals. The lit Cycles row was dropped because only frame 0 has a lit render now.
- Choice: sky handling for outdoor scenes is `sky_inject: prev` (fill sky pixels from the previous output; frame 0 from the stand-in). It was a no-op on the chosen street view (no sky pixels).

## 04:36 to 04:37: Gate 3 dry run, then the overnight GPU chain

- 5 frame dry run of all 11 methods on the fast turn (`runs/2026-11-12_043601_gate3_bistro_int_fast_turn`). Everything runs. Indicative only (4 frames): B1 k=4 is LPIPS 0.030 from B0; B2 N=4 aligned is 0.317; B2 N=4 unaligned is 0.075. This suggests aligned conditioning moves the output far from B0. Flicker is lower for B2.
- Choice: no change to the method list (Step 6 is explicit, no scope expansion). The aligned vs unaligned question stays as the planned N = 4 ablation.
- Launched `scripts/overnight_gpu_chain.sh` at 04:37: Gate 3 on slow_forward, fast_turn, static (each attempted at most twice), then `gate3_analyze.py`, then the oracle preview with a stride sized to end before 09:00.

- Mistake, logged: the new `docs/img/gate0_frames.png` was committed as a **14.9 MB PNG** (commit `43c7409`, pushed). It should have been a compressed JPEG. Since history cannot be rewritten tonight, it stays. If the history is rewritten for the Crytek image anyway, this blob can be dropped at the same time and a JPEG added. From now on, figures in docs/ are written as JPEG or as small PNG plots.

## 04:37 to 07:29: overnight GPU chain

- Gate 3: slow_forward 04:37 to 05:18, fast_turn 05:18 to 05:59, static 05:59 to 06:40. All 11 methods ran on the first attempt, no failures. Analysis written to `docs/gate3/`.
- Oracle preview 06:40 to 07:29. The time budget allowed stride 1 (all 149 frames per trajectory).
- Results and reading: GATES.md, "Gate 3 (PROVISIONAL preview)".

## 07:30 to 07:38: input sensitivity on Bistro interior

- Choice: re-ran Step 2 on the new indoor asset with the time left (10 min GPU, config already in the repo). Reason: the scene changed after Step 2, and the verdict should hold on the scene actually used. Same verdict (GATES.md).
- 07:38: no further GPU jobs were started. Nothing left in tonight's list needs the GPU. Drift guard and unaligned B2 at other N would be new scope.

- **Exterior viewpoints:** picked automatically by ray casting (`scripts/blender_pick_views.py`). The first pass picked rooftops, so it is now filtered to street level. Chosen street view: eye (-18.46, 2.07, 4.48), forward (0.92, 0, 0.38). It shows cobbles, a café and the archway, with 100% coverage to 123 m.
