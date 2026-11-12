# MORNING_REPORT.md: overnight run 2026-11-12 (PROVISIONAL)

Everything below is provisional. No gate was signed, nothing was made public, git history was not
rewritten, nothing was force pushed, no data was deleted. Full timeline: `docs/NIGHT_LOG.md`.
Repo: `github.com/aarnav-kembhavi/warp-predict-refine` (**PRIVATE**), `main` pushed.

## 1. What ran, what was skipped

| Step | Status |
|---|---|
| 1 Decisions in GATES.md | Done (delta 0.126 / 0.063, shared seed, fp16, Gate 0 unsigned). |
| 2 Input sensitivity | Done on Crytek Sponza; repeated on Bistro interior after the Gate 3 runs (`runs/2026-11-12_073025_p0_input_sensitivity_bistro_int`). |
| 3 Assets | Done in time (04:35). **Bistro (CC BY 4.0)** replaces Crytek Sponza; Intel Sponza rejected (conflicting licence header). 0C rerun; new `docs/img/gate0_frames.png`. Needed WSL RAM raised to 20 GB (approved by you before the night). |
| 4 INTERFACES v1 + pack | Done. `docs/INTERFACES.md` v1 draft; pack `data/seq/bistro_interior/{slow_forward,fast_turn,static}`, 150 frames each, float depth/normals/basecolor/roughness/metallic, OpenCV poses, `fd/` PNGs. **Size 4.4 GB.** |
| 5 Reference code | Done: fd_wrapper (GPU tensors), PyTorch `reproject()` (6/6 analytic tests incl. PSNR > 35 dB exactness and static 100% valid), warp_start, metrics (LPIPS/PSNR/SSIM, valid/invalid split), flicker. Sanity checks (a) bit-identical and (b) static N=2 close to previous frame: **pass**. |
| 6 Gate 3 runs | Done, all 11 methods x 3 trajectories x 150 frames, no failures. Tables, plots, contact sheet in `docs/gate3/`. |
| 7 Oracle preview | Done at full stride on all three trajectories. |
| 8 Repo prep | Done: read only `docs/PUBLIC_AUDIT.md`, README, LICENSE (MIT), THIRD_PARTY, .gitignore, smoke test, HARDWARE, CONTRIBUTIONS, explorations/, results/, CODEOWNERS (draft), PR template; private repo created and pushed. Not done (waits for "go public"): branch protection, labels. |

Skipped / not done: drift guard (Phase 4 item, not in tonight's list); exterior scene in Gate 3 (pack
is interior only); full timing protocol (timings are indicative).

## 2. Input sensitivity verdict

On Crytek Sponza indoors the model uses **the base colour and practically nothing else from the
G-buffer**: base colour to mid grey changes the output by 9.6x the seed floor; normals, roughness,
metallic, depth and irradiance each change it by less than the seed does (irradiance: no measurable
effect). Bistro interior gives the same answer: base colour 7.4x the floor, normals 0.049 against
0.055 for the seed alone, everything else at or below 0.02. Outdoors (Bistro exterior, DowntownWest), the depth channel does
matter in the 0C check (constant depth clearly worse).

## 3. Provisional Gate 3: does warp start beat from-noise at equal steps?

**No. On every trajectory and at both deltas, B2 (warp start) is further from the baseline than B1
(from noise) at equal steps.** Mean LPIPS vs B0 at N = k = 4:

| Trajectory | B1 k=4 | B2 N=4 | B1 frames within 0.126 / 0.063 | B2 frames within 0.126 / 0.063 |
|---|---|---|---|---|
| slow_forward | 0.053 | 0.296 | 100% / 93% | 0% / 0% |
| fast_turn | 0.029 | 0.296 | 100% / 100% | 0% / 0% |
| static | 0.149 | 0.553 | 16% / 5% | 3% / 1% |

- By the plan's rules this is **fail type 1** on the moving trajectories (B1 k=4 is within delta,
  and even below the 0.107 closed-loop seed floor) **and fail type 2** (B2 shows artifacts and
  drift; on static it collapses into coloured blocks, see `docs/gate3/gate3_contact.jpg`).
- B2 has lower flicker than B0 everywhere, consistent with it copying its own warped past.
- Ablations at N = 4: unaligned conditioning is much closer to B0 (0.095 / 0.065 / 0.557) but
  still worse than B1; the latent space warp is worst on moving trajectories (0.670 / 0.571).
- Speed: B1 and B2 cost the same at equal steps (1.18 s vs 1.19 s at 4 steps, B0 2.42 s).

## 4. Oracle preview

From the same warped start (previous frame = B0 output), at delta 0.126: slow_forward needs N >= 8
on 96% of frames, fast_turn on 100%, static on 1% (N = 2 suffices on 99%). At delta 0.063 the moving
trajectories need N >= 8 on 100%. That is the plan's "no headroom" signal for moving cameras. Even
N = 10 with aligned conditioning differs from B0 by about 0.08 on moving trajectories. Spearman of
geometry features with oracle N: |rho| <= 0.42, mostly <= 0.29; nowhere near the 0.5 of Gate 4.

## 5. Decisions waiting for you

1. **Gate 0**: look at `docs/img/gate0_frames.png` (Bistro interior + exterior) and the input
   sensitivity tables in `docs/GATES.md`. Sign or not.
2. **Gate 3 (provisional evidence)**: by the plan this would be fail type 1 and type 2. Options per
   PLAN.md: pivot to Track B, write a characterization study, or first try the untested levers
   (drift guard, unaligned B2 at all N, region anchoring, warped irradiance, other fills, outdoor
   scene). This is a team meeting item (TEAM_PLAN Section 7: "If Gate 3 fails, stop and meet the
   same day").
3. **Licence**: LICENSE is MIT, as you chose in the dialog before the night. Confirm.
4. **History rewrite**: the Crytek Sponza render (9.2 MB, commit `b5994f1`) must leave the history
   before going public; the replacement image `43c7409` is a 14.9 MB PNG that should also be swapped
   for a JPEG. Rewrite + force push to the private repo, or start the public repo from a clean
   snapshot? See `docs/PUBLIC_AUDIT.md`.
5. **Go public**: only after 4. Then branch protection, labels (track-g, track-d, track-e,
   exploration, gate), CODEOWNERS handles for Persons 2 and 3.
6. **Choices made on your behalf tonight** (all in NIGHT_LOG.md with reasons): Bistro interior as the
   pack scene and its viewpoints; automatic street viewpoint for the exterior; validity thresholds
   (tau_d 0.02, tau_n 30 deg, tau_c 0.08, untuned); invalid-pixel fill = base colour x median gain;
   latent warp z0 = 0 in non-valid blocks; separate noise / VAE generators (B0 draws a different
   noise sample than in Phase 0); frame 0 shared by all methods; pushed the private repo with the
   Crytek image still in history; sky injection from the previous output for outdoor scenes.
7. **Team items**: share the 4.4 GB pack; INTERFACES v1 needs agreement (note: OpenCV camera there
   vs OpenGL in the current `camera.py`, Track G to switch); Persons 2 and 3 GitHub handles.

## Known problems

- WSL: after the restart systemd spins at about 100% of one core; a zombie python process (PID
  367) exists; harmless for GPU work.
- The 14.9 MB PNG in commit `43c7409` (see decision 4).
