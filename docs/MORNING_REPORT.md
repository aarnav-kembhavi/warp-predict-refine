# MORNING_REPORT.md: measurement-v2 session, 2026-11-19

**Final replication FAILED: on the valid new turn C1, none of the three features reaches |rho| >= 0.4 against oracle k at 0.5x (disoccluded +0.21, depth edges +0.16, fraction valid -0.33), the signs agree with the original, and two of the three intervals include 0.** Earlier, fast_turn_b (a weak test: 32 of 150 frames all sky) also failed. The original outdoor fast_turn result is reported as not replicated, and the paper is the analysis paper. The question is closed.

How it was done (details in `docs/SESSION_LOG.md`, `docs/CLAIMS.md`; first attempt fast_turn_b, then the FINAL attempt C1): preregistered before any run (features, |rho| >= 0.4, same sign, block-bootstrap CI excluding 0, oracle 0.5x decides). New viewpoint eye (-34.46, 2.07, -51.52), forward (0.71, 0, -0.71), ray-cast overlap 0.000 with the original turn. Local rendering was abandoned (memory guard tripped twice); Kaggle GPU Blender is cancelled by Kaggle on all three accounts (known issue, not investigated), so all 150 frames were rendered on Kaggle CPU (3 accounts, all passes present). Device check: features agree with the local CUDA render (Spearman 1.0000, max abs diff <= 5.7e-5) and FrameDiffuser output differs by LPIPS 6e-6 (0.03% of the seed floor), so the device does not matter. The result table is in the SESSION_LOG verdict and CLAIMS.

Final attempt (C1): preregistered validity criteria (at most 5 all-sky frames, max disocclusion >= 0.06, disocclusion std >= half the original's) so that the test could not again be a weak one; the viewpoint came from a geometry-only scan (eye (57.54, 1.95, 32.48), forward (-0.92, 0, -0.38)) and passed on its G-buffers (0 all-sky frames, max disocclusion 0.162, std 0.0348), then the oracle was run once with the identical protocol and seed. Result: same signs as the original but |rho| 0.16 to 0.33 at oracle 0.5x, below the 0.4 bar (CLAIMS has the three outdoor turns side by side). Outdoor static (descriptive): the ruler is invalid at every threshold there (FREEZE passes 15%/65%/93%), so nothing is interpreted.

Weakness of the fast_turn_b test, stated: the new viewpoint is mostly sky (32 of 150 frames have no geometry) and the features barely move (disocclusion at most 2% against about 10% on the original), so the new scene exercised the features far less than the original street. The failure is reported as such; it does not prove the original result was chance. 

Branch `exp/measurement-v2`, one commit per step. Nothing was pushed or made public, no gate was signed, and
`main` was not touched. Full log: `docs/SESSION_LOG.md`. Every number is in `docs/CLAIMS.md` with its run
directory. (The previous morning report, of 2026-11-12, is in git history at `56d43c1`.)

## 1. What ran, what was skipped

| Step | Status |
|---|---|
| 1 Protocol | Done. `src/wpr/eval/references.py`, `docs/EVAL_PROTOCOL.md`, 4 unit tests. |
| 2 Indoor oracle (Bistro interior, 3 × 150 frames) | Done (Kaggle T4). |
| 3a Outdoor Gate 0 | Done, passes (`runs/2026-11-19_005728_m2_input_sensitivity_bistro_ext`, `docs/m2/ext_contact_6.jpg`). |
| 3b Outdoor oracle | **Partial:** slow_forward only. The exterior render was stopped at 01:38 by the harness for low host memory. It was restarted at 09:45 with your go-ahead and stopped again for low memory. fast_turn finished rendering and runs on Kaggle; static did not finish. The first Kaggle attempt failed on a launcher bug (no DowntownWest weights); it was fixed and the rerun succeeded. |
| 3c Indoor vs outdoor | Done (SESSION_LOG). |
| 4a/4b Decoders + TAA, lam sweep | Done (Kaggle T4 training and evaluation). Indoor held-out fast_turn plus the outdoor hold-out. |
| 4c Fidelity vs flicker | Done: `docs/m2/dec_indoor_fast_turn.png`, `docs/m2/dec_outdoor_slow_forward.png`. |
| 4d Speed on the local 3070 | Done for 8 variants (`runs/2026-11-19_032344_m2_speed_fast_turn`). B0 in that run was slowed, so it was re-checked: B0 2375 ms p50 / 2435 p99, k3 full VAE 950 ms (2.50×), fine-tuned TAESD 655 ms (1.54× over k3 full VAE, first run). B0 to the fastest path is about 3.6×, but that crosses runs, so it is an estimate. |
| 5 CLAIMS, PAPER_OUTLINE, COURSE_STATUS | Done. |

## 2. Indoor verdict

**Indoors, step count matters beyond seed noise only below three steps.** Two steps exceed the seed floor
on 95% to 97% of frames; three stay within it on 94% to 100%; four on 100%.

R_k median (p10 to p90), Bistro interior, 149 frames each (`docs/CLAIMS.md`, Step 2 verdict):

| | slow_forward | fast_turn | static |
|---|---|---|---|
| k = 2 | 1.42 (1.14 to 1.60) | 1.39 (1.17 to 1.65) | 1.98 (1.31 to 2.90) |
| k = 3 | 0.60 (0.51 to 0.67) | 0.62 (0.48 to 0.71) | 0.62 (0.39 to 0.87) |
| k = 4 | 0.33 (0.28 to 0.37) | 0.33 (0.23 to 0.40) | 0.27 (0.14 to 0.34) |

Is oracle k constant (one value on ≥ 90% of frames)?
- slow_forward: yes at 0.5×, 1× and 2×.
- fast_turn: no at 0.5× (87%); yes at 1× and 2×.
- static: no at any threshold (78%, 89%, 54%).

The frozen-frame check invalidates 2× on slow_forward, and 1× and 2× on static. Where oracle k varies, it is
a one-step flip.

Second: no geometry feature predicts that flip. None reaches |rho| ≥ 0.5 with a CI excluding 0; the best is
+0.44 [+0.15, +0.68]. **The original claim stays dead, now on a valid ruler.**

## 3. Outdoor verdict

**It splits by trajectory.** Exterior static was not rendered.

- **slow_forward: negative, as indoors.** The best feature is |rho| 0.24.
- **fast_turn: the pre-registered bar is met, so the original claim reopens for this scene.** More
  disocclusion and more depth edges mean more steps are needed:
  - fraction disoccluded vs oracle k at 0.5×: +0.56 [+0.34, +0.67]; vs R_k3: +0.62;
  - depth edge density vs oracle k: +0.53 [+0.30, +0.65];
  - fraction valid vs oracle k: −0.54 [−0.66, −0.30].

  `docs/m2/forest_outdoor.png` (run `runs/kaggle/m2-oracle-ext-ft/runs/2026-11-19_093100_m2_oracle_bistro_ext_fast_turn`).

Post hoc checks on fast_turn:
- The correlation is with the step effect itself, not the seed floor.
- It is robust to bootstrap block length, and there is no time trend.
- **But it is a slow, view-segment effect:** it vanishes after removing a 21-frame running mean.

So the evidence is one trajectory, one seed and a handful of independent view segments, and the effect is
about one step: at 0.5×, 107 frames need 4, 34 need 3 and 5 need 6.

**Weak, and the replication on a new turn failed (see the first line). Report it as unreplicated.**

## 4. Temporal decoder vs TAA

Rule, unchanged: the temporal decoder counts only if some lam sits clearly below the full VAE + TAA curve.

**No lam does, in open loop or closed loop, indoors or outdoors.** Every lam sits above the curve. At equal
flicker, TAA's LPIPS against the same latent is far lower (TAA vs temporal):

| loop | lam 0.25 | lam 1 | lam 4 |
|---|---|---|---|
| closed loop, indoors | 0.006 vs 0.040 | 0.011 vs 0.043 | 0.030 vs 0.087 |
| open loop | 0.010 vs 0.042 | 0.017 vs 0.045 | 0.051 vs 0.099 |

So the temporal decoder is written up as not beating TAA: in these numbers it is worse, not level.

Flicker on the same frames, with the full VAE beside it (`docs/CLAIMS.md`, decoder flicker table), open /
closed loop:
- full VAE: 0.0269 / 0.0274
- stock TAESD: 0.0277 / 0.0289
- fine-tuned TAESD: 0.0249 / 0.0261
- TAA 0.4 / 0.2 / 0.1: 0.0119 / 0.0070 / 0.0040 open, 0.0114 / 0.0062 / 0.0034 closed

Most of the temporal decoder's flicker gain over the full VAE is already there in plain fine-tuned TAESD.

Fine-tuned TAESD is the speed result:
- LPIPS against the same latent: 0.042 vs 0.055 for stock TAESD indoors, 0.060 vs 0.063 outdoors.
- k = 3 frame time: 655 ms p50 vs 1012 ms with the full VAE, 1.54×.

Reusing the latent instead of the VAE encode holds indoors but fails outdoors, so the encode stays.

Caveats for the write-up:
- The flicker metric favours TAA.
- TAA at α ≤ 0.2 goes below the base colour flicker floor (ghosting).
- At k = 3 the UNet is 75% of the frame.

## 5. Which paper, and how strong

An **analysis and measurement paper** (`docs/PAPER_OUTLINE.md`): "Measuring an autoregressive G-buffer
diffusion renderer: what it uses, how many steps it needs, and why closed-loop LPIPS misleads." It has
four parts:
- a same-history protocol with FREEZE and BLUR validity checks (the old 0.126 ruler passes a frozen frame);
- a characterisation: base colour only, decorrelated noise needed;
- negative results with mechanisms (warp start, noise transport, step-count prediction indoors and on slow outdoor motion, feature caching, guided decoding, temporal decoding);
- **one failed replication:** on one fast outdoor turn, disocclusion and depth edges predicted the step need (|rho| 0.53 to 0.63); the preregistered replication on a new turn failed (|rho| <= 0.09). Reported as unreplicated.
- a decoder section where TAA wins.

**Strength:** workshop or short paper (EG / EGSR short, a CVPR workshop, TMLR-style). It is not A*: there
is no winning method, it uses one asset pack, and the model runs outside its training domain. The positive
outdoor result rests on one trajectory and one seed.

The replication failed, so the paper stays the analysis paper. A replication on a viewpoint that exercises large, varying disocclusion
(a street view with buildings, not open sky) would be the only way to revive the "when geometry predicts effort" framing.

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

1. **Exterior render / WSL:** local rendering is no longer needed for the replication (Kaggle CPU did it). `.wslconfig` is
   `memory=24GB`, `swap=8GB`, `autoMemoryReclaim=dropcache` and applied. Local exterior static stays unrendered (static is rendered on Kaggle CPU instead).
2. **Kaggle CUDA Blender:** kernels with Blender `--device CUDA` are cancelled on all three accounts (CPU works). Known issue, not investigated.
3. **FABLE.md is empty on disk.** I did not empty it. It is not staged, and the full version is at commit
   `e0627d6`. Restore it (`git checkout FABLE.md`) or keep it as is?
4. **Replication of outdoor fast_turn:** closed by your instruction (final result in the first line). No further attempt planned.
5. **The Kaggle datasets** `wpr-gdec-ckpt-v1` (private, accounts 1 and 2) and `wpr-ext-ftb-v1` (private, account 3), `wpr-ext-c1-v1` (account 3), `wpr-ext-st-v1` (account 1) were created this session. Keep
   or delete them.
6. Gates 0 and 3 are still unsigned.
