# MORNING_REPORT.md: measurement-v2 session, 2026-11-19

Branch `exp/measurement-v2`, one commit per step. Nothing was pushed or made public, no gate was signed, and
`main` was not touched. Full log: `docs/SESSION_LOG.md`. Every number is in `docs/CLAIMS.md` with its run
directory. (The previous morning report, of 2026-11-12, is in git history at `56d43c1`.)

## 1. What ran, what was skipped

| Step | Status |
|---|---|
| 1 Protocol | Done. `src/wpr/eval/references.py`, `docs/EVAL_PROTOCOL.md`, 4 unit tests. |
| 2 Indoor oracle (Bistro interior, 3 × 150 frames) | Done (Kaggle T4). |
| 3a Outdoor Gate 0 | Done, passes (`runs/2026-11-19_005728_m2_input_sensitivity_bistro_ext`, `docs/m2/ext_contact_6.jpg`). |
| 3b Outdoor oracle | **Partial:** slow_forward only. The exterior render was stopped at 01:38 by the harness for low host memory and not restarted, so fast_turn and static were not rendered. The first Kaggle attempt failed on a launcher bug (no DowntownWest weights); it was fixed and the rerun succeeded. |
| 3c Indoor vs outdoor | Done (SESSION_LOG). |
| 4a/4b Decoders + TAA, lam sweep | Done (Kaggle T4 training and evaluation). Indoor held-out fast_turn plus the outdoor hold-out. |
| 4c Fidelity vs flicker | Done: `docs/m2/dec_indoor_fast_turn.png`, `docs/m2/dec_outdoor_slow_forward.png`. |
| 4d Speed on the local 3070 | Done for 8 variants (`runs/2026-11-19_032344_m2_speed_fast_turn`). B0 in that run was slowed, so it was re-checked: B0 2375 ms p50 / 2435 p99, k3 full VAE 950 ms (2.50×), fine-tuned TAESD 655 ms (1.54× over k3 full VAE, first run). B0 to the fastest path is about 3.6×, but that crosses runs, so it is an estimate. |
| 5 CLAIMS, PAPER_OUTLINE, COURSE_STATUS | Done. |

## 2. Indoor verdict

The needed step count is a 3-or-4 flip. Two steps are too few, and three are always within the seed floor.
No geometry feature predicts which frame needs which: none reaches |rho| ≥ 0.5 with a CI excluding 0; the
best is +0.44 [+0.15, +0.68]. **The original claim stays dead, now on a valid ruler.**

## 3. Outdoor verdict

It is the same, on the one trajectory that rendered. Oracle k spreads more (2, 3, 4; mode 60%) and depth
matters more than indoors (0.74× the seed difference vs 0.03×), but nothing predicts the step need. The
best feature is |rho| 0.24.

## 4. Temporal decoder vs TAA

**Full VAE + a 10-line TAA dominates every temporal decoder point, indoors and outdoors.** The
pre-registered kill criterion was met. The fine-tuned TAESD is kept as a speed result only:
- LPIPS vs the same latent: 0.042 vs 0.055 for stock TAESD indoors, 0.060 vs 0.063 outdoors.
- k = 3 frame time: 655 ms p50 vs 1012 ms with the full VAE, 1.54×.

Reusing the latent instead of the VAE encode holds indoors and fails outdoors, so the encode stays.
Caveat for the write-up: the flicker metric favours TAA, and TAA at α ≤ 0.2 goes below the base colour
flicker floor (ghosting). At k = 3 the UNet is 75% of the frame, so the autoencoder is no longer a lever.

## 5. Which paper, and how strong

An **analysis and measurement paper** (`docs/PAPER_OUTLINE.md`): "Measuring an autoregressive G-buffer
diffusion renderer: what it uses, how many steps it needs, and why closed-loop LPIPS misleads." It has
four parts:
- a same-history protocol with FREEZE and BLUR validity checks (the old 0.126 ruler passes a frozen frame);
- a characterisation: base colour only, decorrelated noise needed;
- negative results with mechanisms (warp start, noise transport, step-count prediction indoors and outdoors, feature caching, guided decoding, temporal decoding);
- a decoder section where TAA wins.

**Strength:** workshop or short paper (EG / EGSR short, a CVPR workshop, TMLR-style). It is not A*: there
is no winning method, it uses one asset pack, the model runs outside its training domain, and outdoors
has one trajectory.

## 6. Missing course deliverables, by owner (`docs/COURSE_STATUS.md`)

- **Track G (Person 3): everything in the CGVR core and every PAGP kernel is missing.** That covers the
  glTF loader, the CUDA rasterizer (vertex stage, clipping, binning, tile raster), its tests and the
  Blender check, `reproject.cu`, `reduce.cu`, the kernel study, streams, and the report sections. No `.cu`
  file exists in any branch. This is the most urgent team item.
- **Track D (Person 1):**
  - The N = 3 stage breakdown now exists (`docs/m2/stage_breakdown_3070.png`).
  - Still missing: channels_last, SDPA, torch.compile, the t(N) model check at other N, Amdahl write-up.
- **Track E (Person 2):** `docs/HARDWARE.md` entry; commit the Track E runs that were "taken on their
  word".

## 7. Decisions waiting for you

1. **Restart the exterior render?** It is needed for outdoor fast_turn and static, and so for a stronger
   3b. It was stopped for host memory; I did not restart it, the WSL keep-alive, or the page-cache loop.
2. **`.wslconfig`:** add `autoMemoryReclaim=dropcache` under `[experimental]` to stop the page-cache
   memory pressure. Not changed.
3. **FABLE.md is empty on disk.** I did not empty it. It is not staged, and the full version is at commit
   `e0627d6`. Restore it (`git checkout FABLE.md`) or keep it as is?
4. **The paper direction:** go with the analysis paper, or spend more compute first (a second asset pack,
   several seeds, outdoor trajectories)?
5. **The Kaggle datasets** `wpr-gdec-ckpt-v1` (private, accounts 1 and 2) were created this session. Keep
   or delete them.
6. Gates 0 and 3 are still unsigned.
