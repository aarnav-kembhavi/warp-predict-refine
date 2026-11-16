# FABLE.md: handoff from the 2026-11-16 exploration session

Read this before continuing the work on branch `exp/noise-transport`. It records what was tried, what
the numbers said, what I would do next and why. Everything here is EXPLORATORY and PROVISIONAL: one
scene (Bistro interior), Hillside weights, fp16, seed 0, 50 frames per trajectory unless stated. No gate
is signed. Rules of `CLAUDE.md` still apply (never invent a number; every figure below names its run).

Section 9 ("Results log") is appended as runs finish. If a claim in sections 1 to 8 disagrees with
section 9, section 9 wins.

## 1. Where the project stood before this session

- Gate 3 (provisional) failed: warp start (B2) is further from the 10 step baseline (B0) than plain few
  step sampling from noise (B1) at equal steps. Track E reproduced it and diagnosed it: B0 regenerates
  fine detail every frame, so a reprojected previous frame is never close enough to be the start.
- Track E also reported (runs not committed, taken on their word): from noise k = 3 is within delta on
  nearly every frame; the oracle step count is 2 or 3 everywhere; no geometry feature predicts it.
- So "geometry predicts the step count" has nothing to predict on this model. The owner said: pivot if
  needed, aim for something publishable.

## 2. What the literature says (searched 2026-11-16)

- Step count is already solved by others with training: AlayaRenderer-Flash (arXiv 2607.18703, 4 step
  distilled, about 31 FPS on an H200), RenderFlow (arXiv 2601.06928, CVPR 2026, single step). We cannot
  out-train these groups. A paper whose only claim is "fewer steps" is dead on arrival.
- Warped noise for temporal consistency exists for video models and estimated flow: How I Warped Your
  Noise (arXiv 2504.03072), Go-with-the-Flow (2501.08331), Warped Diffusion (2410.16152), CameraNoise
  (2605.30774). I found none that uses a rasterizer's exact motion and validity on a per frame
  autoregressive G-buffer renderer.
- Feature caching: DeepCache (CVPR 2024) caches across steps. WorldCache (arXiv 2603.22286) warps cached
  features across denoising steps using latent correlation, no renderer geometry. ReFrame (arXiv
  2506.13814) caches layers of rendering networks across frames, unwarped, motion vectors only as a
  refresh trigger, no diffusion model.
- FrameDiffuser itself (arXiv 2512.16670): reports PSNR / SSIM / LPIPS only, **no temporal metric**;
  about 1 FPS on an RTX 4090; attributes its flicker mainly to the VAE; names distillation as future
  work; dataset and training code not found as released. (Read through a summarising fetch; verify
  against the PDF before citing.)

## 3. What I built (all on branch `exp/noise-transport`, pushed)

| File | What it is |
|---|---|
| `src/wpr/diffusion/noise_transport.py` | Initial noise from an integer ID field. Policies: iid, fixed, warp (IDs follow the exact reprojection, fresh where invalid), world (hash of the quantised world position). Exactly unit variance per latent pixel. Tests in `tests/test_noise_transport.py`. |
| `src/wpr/diffusion/cached_unet.py` | Manual UNet and ControlNet forward with a DeepCache style shallow pass. The full pass is bit identical to the stock wrapper (`lab_run.py --check`, max abs latent difference 0). Plans: F full, S same frame cache, X previous frame cache warped along the reprojection (always exactly one frame old). |
| `src/wpr/diffusion/gdec.py` | G-buffer guided tiny decoder: the TAESD decoder plus zero initialised injections of full resolution G-buffer features; optional history input (warped previous output + validity). |
| `scripts/lab_run.py` | General closed loop runner. Variants set steps, plan, noise policy, alpha, warp start, VAE (sd / taesd / gdec), condition (image / latent), refresh rules. Logs LPIPS vs B0, flicker, tLPIPS, flicker floor, milliseconds. |
| `scripts/lab_table.py` | Prints `summary.json` files as a table. |
| `scripts/gdec_make_data.py`, `scripts/gdec_train.py` | Data and training for gdec (`--no-gbuffer` control, `--temporal` variant). |
| `scripts/kaggle_launch.py` | Push / status / fetch of a Kaggle GPU kernel that carries the working tree. Accounts in `.env` (git ignored). Dataset `<user>/wpr-pack-v1` (private, 60 frames per trajectory, float16) exists on all three accounts. |
| `configs/x_*.yaml` | The experiment configs. |

Kaggle usage:

```
python scripts/kaggle_launch.py push   --account 2 --name myexp --cmd "python scripts/lab_run.py configs/x_lab_noise.yaml"
python scripts/kaggle_launch.py status --account 2 --name myexp
python scripts/kaggle_launch.py fetch  --account 2 --name myexp     # -> runs/kaggle/myexp/
python scripts/kaggle_log.py runs/kaggle/myexp/wpr-myexp.log 0      # filtered log
```

Known Kaggle facts: the image ships a torchao that breaks peft (the kernel uninstalls it); outputs can
only be fetched after the kernel finishes; accounts 1 and 2 sat in the queue for a long time on
2026-11-16; kernels use `machine_shape: NvidiaTeslaT4`.

## 4. Findings so far (each with its run)

Local runs are on the RTX 3070 Laptop. Timings moved between sessions (B0 was 2.4 s per frame in Phase
0 and 1.3 to 1.4 s here), so compare timings only within one run.

1. **Fixed noise destroys the closed loop.** Same initial noise every frame, 10 steps, fast turn: the
   output freezes (LPIPS to the previous frame 0.03 while the camera turns 3 degrees per frame), flicker
   0.19 against 0.030, and the picture decays into garbage by frame 10 to 49.
   Run `runs/2026-11-16_201814_x_noise_transport_fast_turn`. So the model needs noise that is
   decorrelated from its own previous output; correlated noise plus feedback is unstable.
2. **Geometry warped noise is stable and lowers flicker a little.** Fast turn, 10 steps: flicker 0.0244
   against 0.0301 for i.i.d. noise. It does **not** make the warped previous frame a better start
   (LPIPS warped previous vs current 0.253 against 0.255). Same run. Partial run only (killed after
   the first warp rows); the Kaggle sweep `lab-noise` covers all trajectories.
3. **Aligned warp start is a real quality loss, not tone drift.** After matching per channel mean and
   standard deviation to B0, LPIPS stays at 0.28 (`scripts/x_tone_check.py` on the same run). The frames
   are washed out and green tinted. Unaligned warp start (B2u, N = 4) is 0.063 from B0 with flicker
   0.0217 against 0.0301: more stable, less faithful.
4. **Feature caching gives no Pareto gain.** Fast turn, run
   `runs/2026-11-16_204206_x_lab_xframe2_fast_turn`: k4 all full 0.029 at 664 ms; k3 all full 0.054 at
   556 ms; k4 XFXF (cross frame warped cache on steps 0 and 2) 0.050 at 555 ms; k4 FSFS (same frame cache)
   0.049 at 548 ms. The shallow pass still runs the 64x64 blocks, which are most of the cost. An earlier
   version that reused stale caches drifted (0.16); fixed by always using the previous frame's full
   pass. Caching with warped noise lowers flicker (0.0253) but costs fidelity (0.105).
5. **The VAE is half the frame at 4 steps.** Run `runs/2026-11-16_203505_x_lab_taesd_fast_turn`: k4 with
   the SD VAE 680 ms (2.06x over B0 in that run); k4 with TAESD 605 ms and LPIPS 0.086 (within 0.126 on
   100% of frames, within 0.063 on 10%); k3 with TAESD 417 ms, 0.098. TAESD alone at 10 steps is already
   0.081 from B0, so almost all of that distance is the decoder, not the step count.

## 5. The direction I would bet on: G-buffer and reprojection guided decoding

Thesis: in an autoregressive G-buffer diffusion renderer, once the step count is cut (which is easy and
already known), the autoencoder is the bottleneck and, by FrameDiffuser's own account, the main source
of flicker. The rasterizer already holds exactly what a 64x64 latent cannot: full resolution edges,
albedo, and exact correspondences to the previous frame. So decode with a tiny network that reads the
latent **and** the G-buffer **and** the reprojected previous output with its validity mask. This is
"warp, predict, refine" moved from the denoiser (where it failed) to the decoder (pixel space, cheap,
and where temporal reuse is a standard, well behaved operation).

Claims to test, in order:

1. gdec (no history) closes most of the TAESD gap to the full VAE at TAESD cost. Control:
   `gdec_train.py --no-gbuffer` (fine tuned TAESD on the same data). If the control does equally well,
   the G-buffer adds nothing and the claim is only "fine tune TAESD", which is not a paper.
2. Temporal gdec lowers flicker below the full VAE's at equal or better fidelity. Compare against the
   `target_full_vae` and `taesd` rows printed by `gdec_train.py --temporal`. Sweep `--lam` (0.25, 1, 4):
   it trades fidelity for stability; report the curve, not one point.
3. `cond: latent` (reuse the previous final latent as the ControlLoRA condition) removes the VAE encode
   with no quality loss. Not yet measured. If it holds, the full fast path is: k = 3 or 4 from noise,
   no encode, gdec decode.
4. Geometry driven behaviour comes back honestly: validity decides where history is trusted (per
   pixel), which is exactly what the rasterizer knows. Ablate: no validity mask, validity from depth
   only, full validity.

What would make it publishable (be honest about each):

- More than one scene and held out scenes. Today: train on slow_forward + static, validate on fast_turn,
  all in the same room. That is a smoke test, not evidence of generalisation. Needed: Bistro exterior
  (DowntownWest weights exist) and at least one more asset; train on some scenes, test on others.
- Ground truth. Everything is measured against B0, which is itself a random sample (seed floor 0.063
  same history, 0.107 closed loop). A decoder paper can use a clean reference: the full VAE decode of
  the *same latent*. That removes the seed problem for claims 1 and 2. Use it.
- Temporal metrics with exact geometry: flicker on valid pixels, with the base colour flicker as the
  resampling floor (`flicker_floor` in `lab_run.py`), plus tLPIPS. FrameDiffuser reports none; this
  alone is a contribution to the evaluation of this model class.
- Baselines a reviewer will ask for: TAESD, fine tuned TAESD, full VAE, full VAE + a classical temporal
  filter (exponential blend of the warped previous output on valid pixels: a 10 line TAA), and a
  post-hoc learned stabiliser if time allows. If plain TAA after the full VAE matches temporal gdec, the
  claim shrinks to speed.
- Speed measured properly (20 warm up frames, 200 timed, p50 and p99), on the 3070 and on a T4.

Honest odds: this is a solid course project and a plausible workshop or short paper. A top venue would
need the multi scene evidence, a user-visible quality win in video, and probably a comparison on the
FrameDiffuser training domain (Unreal scenes), which we do not have. Do not promise A*.

## 6. Decision tree for the next sessions

- **gdec beats the no-G-buffer control clearly** (say, half the remaining LPIPS gap or more on held out
  views): go all in on section 5. Next: temporal variant, lam sweep, `cond: latent`, Bistro exterior,
  second asset, proper timing, video figure.
- **gdec is no better than fine tuned TAESD**: the G-buffer is not adding information the latent
  lacks at this resolution. Then try 1024 output from a 64x64 latent (G-buffer guided upsampling
  decode: the renderer can rasterise at any resolution, the latent cannot). That is a stronger test of
  the same idea, because the missing information is then unambiguous.
- **Temporal gdec does not beat "full VAE + TAA"**: keep gdec for speed only, and make the paper about
  the analysis (section 7).
- **Kaggle `lab-noise` shows warped noise lowers flicker on all trajectories at k = 4 with LPIPS vs B0
  under the seed floor**: include noise transport as a free, training free add on. Check `alpha`
  (partial correlation) rows: they locate the stability boundary between i.i.d. (stable) and fixed
  (collapse); that boundary is a nice figure.
- **Nothing in section 5 works**: write the characterisation study (section 7). It is still a paper
  shaped object for a workshop.

## 7. The analysis paper that already exists in the data

Title idea: "What does an autoregressive G-buffer diffusion renderer actually use?" Contents, all
measured:

- It uses base colour and almost nothing else indoors (input sensitivity, `docs/GATES.md`).
- It needs fresh noise to stay stable in closed loop (finding 1); geometry transported noise is the
  stable way to correlate noise (finding 2).
- Temporal reuse in the denoiser fails for a specific reason (Track E diagnosis; finding 3), and
  caching is dominated by fewer steps (finding 4).
- Closed loop LPIPS against a stochastic baseline mostly measures divergence, and a threshold of 0.126
  passes a frozen frame (Track E). Propose the fix: same-latent references for decoder claims,
  same-history references for sampler claims, and geometry based temporal metrics.
- Few steps from noise already matches the baseline within the seed floor; after that the VAE dominates
  (finding 5).

## 8. Other ideas I thought of and did not get to

1. **1024 or 2K guided decode** (see the decision tree). Possibly the strongest version of the idea.
2. **Encoder side**: besides `cond: latent`, try conditioning on the latent warped by the latent grid
   (`latent_aligned` conditioning failed at warp start, but that mixed two changes).
3. **Noise transport inside warp start**: B2u with warp noise was never completed (the local run was
   killed). `lab_run.py` supports it: `{steps: 10, warp_start: 4, noise: warp}`.
4. **World anchored noise LOD**: `world_scale` 2 or 4 (coarser voxels, more duplication, more temporal
   stability, less spatial independence). Only 1.0 was configured.
5. **Self distillation on Kaggle** (LCM style, teacher = 10 step model on our G-buffers). Low novelty
   after AlayaRenderer-Flash; only worth it as an engineering baseline.
6. **Decoder only temporal supersampling**: feed the history at sub-pixel jittered camera offsets, as
   TAA and DLSS do. Needs jittered renders from Track G.
7. **A drift guard for unaligned warp start**: every R frames run from noise. Track E measured refresh
   intervals for aligned starts only.
8. **Exposure of the stability boundary**: sweep alpha for fixed and warp noise at several step counts
   and plot flicker and collapse time.
9. **Outdoor scene**: depth matters outdoors (Gate 0 Part 3), so the "base colour only" result may not
   hold there, and geometry features might predict more. Nobody has run Gate 3 outdoors.

## 9. Results log (appended as runs finish)

See below. Format: date time, run directory, table or key numbers, one line reading.

