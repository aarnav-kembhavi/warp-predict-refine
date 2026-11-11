# RESULTS.md

Running results, one section per phase. Every number here comes from a run under `runs/`.

## Phase 0

Setup: Hillside weights, SD 1.5 base, UniPC, 10 steps, guidance 1.0, 512x512. Blender Sponza, slow
forward path down the nave, `depth_far = 400 m`. RTX 3070 Laptop 8 GB, WSL2, on AC power,
performance power plan.

### Equivalence

Our GPU-tensor wrapper reproduces the stock FrameDiffuser pipeline call bit for bit: latent max
absolute difference 0.0 (`runs/2026-11-11_190806_p0_hillside_sponza_fp16_stock_equivalence`).

### Where the time goes (10 step baseline)

| Stage, median ms per frame | fp16 | fp32 |
|---|---|---|
| G-buffer prep | 1.3 | 1.2 |
| VAE encode | 110.6 | 131.3 |
| ControlNet (10 steps) | 440.3 | 942.6 |
| UNet (10 steps) | 1829.1 | 3291.2 |
| Scheduler (10 steps) | 28.5 | 29.0 |
| VAE decode | 234.7 | 2080.5 |
| `t_fixed` | 347 | 2213 |
| `t_step` | 230 | 426 |
| `f` | 0.131 | 0.342 |
| Frame, uninstrumented, p50 / p99 | 2378 / 2460 | 4572 / 6346 |
| Peak VRAM reserved (MB) | 4950 | 8266 (exceeds 8 GB, spills) |

Runs: `runs/2026-11-11_223117_p0_hillside_sponza_fp16_profile`, `runs/2026-11-11_225026_p0_hillside_sponza_fp32_profile`.

### Seed noise floor (fp16, 50 frames, LPIPS AlexNet)

| | LPIPS mean | PSNR mean |
|---|---|---|
| Closed loop, seed 0 vs seed 1 | 0.107 | 21.49 dB |
| Same previous frame, seed 0 vs seed 1 | 0.063 | 25.42 dB |
| Same seed repeated | 0.000 | identical |

Run: `runs/2026-11-11_233330_p0_hillside_sponza_fp16_noise_floor`.

### Convention sweep (0C)

The depth scale dominates. LPIPS against the Cycles proxy falls from 0.684 (30 m) to 0.451 (400 m).
A constant white depth control scores 0.443. Normal and base colour variants change it by less than
0.05 once depth is fixed. Details and all run ids: `docs/CONVENTIONS.md`.

Gate 0 evidence and open decisions: `docs/GATES.md`.
