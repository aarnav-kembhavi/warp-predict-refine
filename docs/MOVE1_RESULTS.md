# MOVE1_RESULTS.md: CUDA kernels, GTAA, accelerated UNet, end to end (Salvage run, 2026-11-21)

Gates preregistered in `docs/GATES.md` "Salvage gates" (commit 7ea39d1). Operationalisation of undefined words written before any GTAA output existed: `docs/SESSION_LOG.md`
("Salvage overnight run", item 6). Nothing below changes a gate, a metric or a threshold. All timings are from the local RTX 3070 Laptop (nothing else on the GPU), fp16, WSL2.

## Verdicts

| Gate | Verdict | One line |
|---|---|---|
| G-K1 reprojection kernel | **PASS** | 1.8e-7 max abs error, 0 differing mask pixels in 894 real pairs, 7.7x (512) / 9.7x (1080p) faster than the PyTorch reference |
| G-K2 GTAA kernel | **PASS** | 2.4e-7 max abs error vs `gtaa_ref.py` on the same inputs |
| G-M1 GTAA quality | **FAIL on interior and exterior** | (a) flicker reduction below plain TAA at every alpha; (b) and (c) pass; (d) valid |
| G-M2 UNet acceleration | **PASS, thin margin** | UNet stage 1.40x in the pipeline (1.39x in a second measurement), LPIPS vs eager <= 2.1e-5. Almost all of it is the LoRA merge; `torch.compile` alone gave 0.98x |
| Total speed | **4.75x vs B0** | B0 2384.4 ms -> full stack 501.6 ms p50 (same run) |

## 1. Kernels (G-K1, G-K2)

Run `runs/2026-11-21_032150_kernel_gate` (894 pairs: Bistro interior and exterior, three trajectories each, 149 pairs each). Details, speeds and design choices in `kernels/BENCH.md`.
A first run, `runs/2026-11-21_031655_kernel_gate`, found a one pixel validity flip (kernel held the 0.02 depth tolerance as float32, the reference compares float64). Fixed, rerun passes.

| | result | threshold |
|---|---|---|
| max abs error of warped image | 1.79e-7 | <= 1e-4 |
| validity mask agreement (worst pair) | 1.0 | >= 0.999 |
| p50 reproject 512x512, kernel vs PyTorch reference | 0.877 vs 6.74 ms | faster |
| max abs error, fused GTAA vs its reference (same inputs) | 2.4e-7 | <= 1e-3 |
| p50 GTAA fused 512x512 / 1080p | 0.781 / 2.47 ms (reference 7.63 / 31.6 ms) | |

GTAA kernel inputs in this gate are stand-in images, not model outputs. In the end to end eval the CUDA chain and the reference chain stay within one 8 bit level (max 3.5e-3 over a chain)
because tiny float differences flip an 8 bit rounding and the flips accumulate in the closed chain; with identical inputs the difference is 2.4e-7 (frame 1 of both runs: 1.8e-7).
`runs/2026-11-21_033521_move1_int_both`: 100 of 149 frames show a chain difference above 1e-3 for that reason; flicker values of the two chains differ by at most 3.7e-8.

## 2. GTAA quality (G-M1), same history protocol

Interior: Bistro interior fast_turn, Hillside weights. Exterior: Bistro exterior slow_forward, DowntownWest weights. 149 frames each, one seed pair (B0 seed 0, floor seed 1).
Runs: `runs/2026-11-21_033521_move1_int_both`, `runs/2026-11-21_035003_move1_ext_both` (B0 loop, seed floor, all chains). Gate arithmetic: `scripts/move1_gate_report.py` -> `gm1.json` in each run dir.
Raw frame = 3 steps + fine tuned TAESD from B0's history; every post processor has its own 8 bit chain. Medians over frames. Alpha 0.1 is the gate alpha (GTAA default, same alpha for TAA).

| scene | method (alpha 0.1) | flicker reduction (median) | q = LPIPS(out; raw) / seed floor | LPIPS-map error on validity = 0 px | flicker (median) |
|---|---|---|---|---|---|
| interior | raw | 0 | 0 | 0 | 0.0237 |
| interior | plain TAA | **0.842** | 1.808 | 0.0818 | 0.0037 |
| interior | GTAA | 0.484 | **0.921** | **0.0416** | 0.0120 |
| exterior | raw | 0 | 0 | 0 | 0.0183 |
| exterior | plain TAA | **0.844** | 1.934 | 0.1027 | 0.0029 |
| exterior | GTAA | 0.694 | **1.090** | **0.0550** | 0.0056 |

| gate part | interior | exterior |
|---|---|---|
| (a) GTAA flicker reduction >= plain TAA | **fails** (0.484 vs 0.842) | **fails** (0.694 vs 0.844) |
| (b) error on validity = 0 pixels lower by >= 10% | passes by the LPIPS map (49% lower), see caveat | passes (46% lower) |
| (c) q no worse than TAA | passes (0.921 vs 1.808) | passes (1.090 vs 1.934) |
| (d) FREEZE and BLUR fail the test | valid: 0% of frames pass (a) and (c) for both | valid: FREEZE 0%, BLUR 0% (alpha 0.1) |
| **G-M1** | **FAIL** | **FAIL** |

The same holds at alpha 0.2 and 0.4 on both scenes (all `G-M1: false` in `gm1.json`; (a) fails each time). In exterior alpha 0.2 FREEZE passed (a) and (c) on 0.7% of frames (one frame of 149), below the 10% limit.

**Caveat on (b), stated before anyone reads it as a win.** Plain TAA and GTAA both output the current frame on every invalid pixel, so the pixel error there is exactly 0 for both (preregistered note 2 predicted a tie).
The nonzero numbers come from the LPIPS map, whose receptive field leaks from neighbouring valid pixels, and GTAA is closer to the raw frame than TAA everywhere because its clamp pulls history toward the current frame. So (b) "passes" because of how the metric works, not because GTAA handles disocclusions better.

**What the numbers say.** The 3x3 YCoCg clamp rejects much of the history the temporal average needs. It removes less flicker than plain TAA (0.48 vs 0.84 reduction) and in return stays closer to the raw frame (q 0.92 vs 1.81). Supplementary, not a gate (TAA curve = linear interpolation between raw and TAA alpha 0.4, 0.2, 0.1 medians of `summary.json`; q at the flicker GTAA reaches): interior, GTAA alpha 0.1 / 0.2 / 0.4 has q 0.921 / 0.811 / 0.554 where TAA at the same flicker has 0.657 / 0.591 / 0.468, so GTAA is above (worse than) the TAA curve at all three points.
Exterior, GTAA q 1.090 / 0.781 / 0.422 against TAA 1.012 / 0.782 / 0.480: on the curve (slightly worse, equal, slightly better). So the clamp buys no better flicker/fidelity trade-off than simply choosing a different TAA alpha. This is consistent with Gate A: the flicker is fine scale shading regenerated each frame; accumulating more of it (TAA) removes it, clamping to the current neighbourhood keeps it.
The 3x3 clamp was specified by the brief; other clamp variants (variance clipping, larger neighbourhoods) were not tried.

Not measured: per-frame tLPIPS is stored in `frames.csv` but not analysed here; one trajectory per scene; one seed pair; exterior uses the interior fine-tuned decoder (not trained outdoors).

## 3. UNet acceleration (G-M2)

Preregistered: UNet stage speedup >= 1.3x vs fp16 eager, LPIPS vs fp16 eager at same seed and inputs <= 0.01. "Eager" = the pipeline as used for B0: PEFT ControlLoRA unmerged, fp16.
Tried in the order of the brief; stopped when the gate passed. TensorRT and torch_tensorrt were NOT tried (`scripts/trt_unet.py` was written and never run; tensorrt 10.9 and onnx are installed in the `wpr` env).

Isolated UNet forward on a captured real input (`runs/2026-11-21_032438_unet_accel`, `runs/2026-11-21_033039_unet_accel`; p50 ms, 200 calls):

| variant | p50 ms | speedup vs eager | LPIPS vs eager (max of 8 frames) |
|---|---|---|---|
| eager (unmerged LoRA) | 78.1 (run 1), 80.6 (run 2) | 1 | 0 |
| torch.compile default | 80.1 | 0.98 | 2.4e-5 |
| torch.compile reduce-overhead (CUDA graphs) | 78.7 | 0.99 | 2.4e-5 |
| LoRA merged, eager | 54.3 | 1.48 | 1.8e-5 |
| LoRA merged + compile default | 55.0 | 1.46 | 1.9e-5 |
| LoRA merged + compile reduce-overhead | 60.7 (run 1) | 1.29 | 2.1e-5 |
| LoRA merged + reduce-overhead + channels_last | 53.4 | 1.51 | 2.0e-5 |
| LoRA merged + compile max-autotune (no CUDA graphs) | 64.0 | 1.26 | 2.0e-5 |

In the pipeline the picture is different, and this is the number the stage breakdown uses: `runs/2026-11-21_044427_unet_stage_inpipeline` (`unet` stage, summed over 3 steps, synchronised per stage):

| variant | unet stage ms / frame | speedup | LPIPS vs eager (max) |
|---|---|---|---|
| eager | 546.2 | 1 | 0 |
| LoRA merged | 476.7 | 1.146 | 1.8e-5 |
| LoRA merged + reduce-overhead | 411.8 | 1.326 | 1.9e-5 |
| **LoRA merged + reduce-overhead + channels_last** | **392.4** | **1.392** | 2.0e-5 |
| (same weights, eager again, after the above) | 439.5 | 1.243 | 1.7e-5 |

Final latency run `runs/2026-11-21_044839_move1_latency`: unet stage 549.9 -> 392.8 ms = **1.40x**. **G-M2 passes** at 1.39 to 1.40x with LPIPS 2e-5 (limit 0.01).

Reading, and why the margin is thin: (1) the speedup is the LoRA merge plus CUDA graphs plus channels_last; `torch.compile` alone does nothing (0.98x, 0.99x). (2) An isolated UNet call takes 79 ms but the in-pipeline UNet forward takes about 131 ms (CUDA events inside `denoise`) and 182 ms as the synchronised stage, so the eager pipeline is partly CPU launch bound; CUDA graphs help there and not in the isolated loop. These diagnosis numbers come from the console output of `scripts/unet_diag.py` (not saved in a run directory). (3) The "eager again" row (1.243) shows ordering and thermal effects of order 10%, bigger than the margin over 1.3, so 1.39x is one good measurement, not a tight estimate. The final latency run (1.40x) is an independent second one.
(4) Merging the LoRA fixes the ControlLoRA weights; it removes the ability to switch the adapter off, which this pipeline does not use.

## 4. End to end latency and stage breakdown (local RTX 3070)

Run `runs/2026-11-21_044839_move1_latency`: Bistro interior fast_turn, closed loop, 149 frames, 20 warm-up dropped, 129 timed. p50 / p99 uninstrumented; stages are medians of a second, per-stage synchronised pass (they sum to more than p50 because of the synchronisation). VRAM is peak reserved.
An earlier complete run with an eager-merged "full stack" (`runs/2026-11-21_040450_move1_latency`: B0 2397.8, k3 + ft 663.6, full stack 590.6 ms) is superseded by this one.

| configuration | p50 ms | p99 ms | speedup vs B0 | UNet | ControlNet | decode | VAE/TAESD encode | reprojection (PyTorch) | GTAA / TAA | scheduler + noise + g-buffer | VRAM MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B0 (10 steps, full VAE) | 2384.4 | 2431.0 | 1.00 | 1829.1 | 441.8 | 235.0 | 111.3 | | | 33.1 | 4064 |
| 3 steps + fine tuned TAESD | 656.3 | 685.1 | 3.63 | 549.9 | 133.1 | 24.7 | 18.1 | | | 8.1 | 4066 |
| + plain TAA | 662.0 | 696.9 | 3.60 | 549.7 | 133.0 | 24.7 | 18.1 | 7.1 | 0.3 | 8.2 | 4066 |
| + GTAA (PyTorch ref) | 663.5 | 687.9 | 3.59 | 549.7 | 133.1 | 24.7 | 18.1 | 7.1 | 1.1 | 8.2 | 4066 |
| + GTAA (CUDA, fused) | 655.7 | 687.9 | 3.64 | 548.9 | 133.1 | 24.7 | 18.1 | (inside GTAA) | 1.3 | 8.0 | 4066 |
| full stack (+ accelerated UNet) | **501.6** | 544.1 | **4.75** | **392.8** | 133.2 | 24.7 | 18.1 | (inside GTAA) | 1.3 | 8.7 | 4344 |

Reading: GTAA costs 1.3 ms with the CUDA kernel (reprojection fused in) against 8.2 ms for the PyTorch reference path (reprojection 7.1 + blend 1.1), i.e. the kernel saves about 7 ms of a 656 ms frame (1%). The pipeline is UNet bound: in the full stack the UNet is 68% of the instrumented time, ControlNet 23%. FREEZE and BLUR have no latency (they are quality baselines only).
The step 3 to step 10 decision and the decoder speedups were measured earlier (CLAIMS D4); here B0 -> k3 + ft is 3.63x in one run.

## 5. Full stack quality

The accelerated UNet changes the output by LPIPS <= 2.1e-5 on 8 frames (section 3). End to end, `runs/2026-11-21_051910_move1_int_eval_accel` and `runs/2026-11-21_052142_move1_ext_eval_accel` (same B0 history, accelerated UNet, GTAA chains):
interior flicker reduction TAA/GTAA 0.843/0.484, q 1.806/0.920; exterior 0.844/0.695, q 1.934/1.092; `G-M1` unchanged (fails on (a)). Raw flicker medians 0.02372 (accelerated) vs 0.02374 (eager) interior, 0.01829 vs 0.01830 exterior.
An earlier accelerated eval with the merged-LoRA-only UNet (`runs/2026-11-21_043548_move1_int_eval_accel`, `..._043814_move1_ext_eval_accel`) is superseded and not used.

## 6. What this means for the paper claim

GTAA as specified does not beat plain TAA on flicker; plain TAA remains the best post-decoder stabiliser we measured. The useful Move 1 results are systems results: 4.75x over B0 on a 3070 (the UNet acceleration changes the output by LPIPS 2e-5; the 3 step + fine tuned decoder frame is 0.98x the seed floor away from B0 on the interior and 2.74x on the exterior, whose decoder was not trained outdoors: median q_b0 of the raw chain in `runs/2026-11-21_033521_move1_int_both` and `runs/2026-11-21_035003_move1_ext_both`), the CUDA reprojection and GTAA kernels, and a negative result on geometry-aware history rejection.

## 7. Closeout: TensorRT, repeated runs with confidence intervals (2026-11-21, local RTX 3070)

Preregistered G-TRT (`docs/GATES.md`, Closeout gates): the TensorRT UNet is a speed number only; valid only if LPIPS vs fp16 eager at the same seed and inputs is <= 0.01.

**What was built.** LoRA merged; UNet and ControlNet exported to ONNX (legacy exporter, opset 17, static shapes, fp16 weights) and built into fp16 TensorRT 10.9 engines with a 3 GB workspace (`scripts/trt_engines.py`; UNet engine 363 s to build, ControlNet 166 s; engines are specific to this GPU). `torch_tensorrt` and the ONNX Runtime TensorRT provider were not needed. The ONNX files were deleted afterwards to free disk (engines kept in `~/wpr_models/trt`).
Plugged into `FrameDiffuser.denoise_from` by replacing `fd.unet.forward` and `fd.controlnet.forward` (`trt_engines.install`).
Problem found and fixed: with both engines, the PyTorch UNet and ControlNet weights still on the GPU, the 8 GB card oversubscribed and the ControlNet stage took 3651 ms; moving the PyTorch copies to the CPU after installing the engines (2.7 GB free afterwards) fixed it (test runs `..._135557_move1_latency_trttest`, `..._141010_...`).
The engine alone (isolated, events): UNet 1.83x faster than the eager UNet with unmerged LoRA, LPIPS vs eager max 2.4e-4 (`runs/2026-11-21_134219_trt_unet`); ControlNet engine 19.4 ms per call (eager ControlNet about 44 ms).

**Repeated measurement.** 5 independent repeats (separate processes, group order rotated), `scripts/lat_repeats.sh`, aggregated by `scripts/lat_aggregate.py` (bootstrap, 2000 resamples of the 5 repeats, median and 95% interval; with n = 5 the interval is close to the min-max range), summary `docs/lat_repeats_summary.json`; run directories `runs/2026-11-21_*_move1_latency_rep{1..5}{A,B,C}`.
Same protocol as section 4 (Bistro interior fast_turn, closed loop, 129 timed frames, p50 per repeat). Speedups are paired per repeat (B0 of repeat r over the configuration of repeat r).

| quantity | median [95% CI] over 5 repeats |
|---|---|
| B0 (10 steps, full VAE) p50 | 2424.4 ms [2412.5, 2431.2] |
| 3 steps + fine tuned TAESD (eager) p50 | 668.0 ms [666.6, 672.0]; 3.62x vs B0 [3.61, 3.64] |
| full stack, torch.compile UNet (the run 1 stack) p50 | 510.4 ms [508.8, 511.7]; **4.74x vs B0 [4.72, 4.77]** |
| **full stack, TensorRT UNet + ControlNet p50** | **380.5 ms [379.7, 383.6]; 6.35x vs B0 [6.32, 6.40]** |
| UNet stage, eager unmerged (3 steps, stage timer) | 560.3 ms [557.7, 564.6] |
| UNet stage, compile stack | 402.7 ms [401.3, 404.3] |
| UNet stage, TensorRT stack | 309.3 ms [306.9, 310.5] |
| **G-M2 recomputed**: UNet stage speedup, compile stack vs eager | **1.395x [1.379, 1.402]** (>= 1.3 holds over all 5 repeats) |
| UNet stage speedup, TensorRT stack vs eager | 1.82x [1.80, 1.83] |
| LPIPS vs fp16 eager, 3 step frames, max over 8 frames, compile stack / TensorRT stack | 2.4e-5 / 3.4e-4 |

G-M2 (>= 1.3x, LPIPS <= 0.01) holds, and the thin margin worried about in run 1 is a statement about one early measurement: five repeats agree within 2% (CI 1.38 to 1.40). G-TRT: valid (3.4e-4 <= 0.01); number reported: 380.5 ms p50, 6.35x vs B0.
Stage breakdown, TensorRT stack (instrumented medians of repeat 1, ms): UNet 309, ControlNet 100, TAESD-ft decode 25, encode 18, scheduler 7, GTAA 1.4, g-buffer 1.4. The stage timer synchronises per stage, so the instrumented total (about 470 ms) exceeds the uninstrumented p50 (380 ms); the UNet stage is 66% of the instrumented total.
Caveats: (a) engines are fp16 with default tactics, no calibration or fp8; (b) the TensorRT stack frees the PyTorch UNet and ControlNet from the GPU (resident memory is lower, but the stack cannot fall back to eager without reloading); (c) during repeats 3 to 5 I also ran light CPU jobs (Kaggle downloads, a Blender-output packing job); the run to run spread stayed under 1.5% so no effect is visible, but it is not a clean-room measurement; (d) the speedup of the stage timer for TRT (1.82x) matches the isolated engine ratio (1.83x), so the instrumented stage is trustworthy here.
