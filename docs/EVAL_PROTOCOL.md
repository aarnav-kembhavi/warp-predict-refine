# EVAL_PROTOCOL.md: how fidelity and temporal claims are measured (measurement-v2)

Code: `src/wpr/eval/references.py`, driver `scripts/oracle_v2.py`, tests `tests/test_references.py`.
This replaces the fixed thresholds (delta 0.126 / 0.063 against a closed loop B0) for every claim made
from 2026-11-19 on. Earlier numbers stay valid as what they measured, but no threshold of the old kind
is used again.

## Why the old ruler was too coarse

The old comparison put each method in its own closed loop and measured LPIPS against B0's closed loop
frame. Two runs of a stochastic model drift apart even with identical settings (closed loop seed
difference 0.107, Phase 0), so the measurement mixes the method's error with closed loop divergence.
And the old threshold 0.126 was passed by showing the previous frame again (Track E). A ruler that
passes a frozen frame cannot rank step counts.

## The reference: same history

For each frame t of a trajectory:

| Quantity | Definition |
|---|---|
| history h_t | B0's own output at t-1, 8 bit (B0 = 10 steps from noise, seed 0, closed loop) |
| reference B0_t | 10 steps, seed 0, history h_t (this is B0's closed loop frame t) |
| seed floor | LPIPS(10 steps, seed 1, history h_t ; B0_t) |
| step effect k | LPIPS(k steps, seed 0, history h_t ; B0_t), k in {1, 2, 3, 4, 6, 8} |
| **R_k** | **step effect k / seed floor, per frame** |
| FREEZE | LPIPS(h_t ; B0_t): show the previous output again |
| BLUR | LPIPS(Gaussian blur of B0_t, sigma 2 px ; B0_t) |

"Seed s" means noise and VAE posterior sample both drawn from `frame_seed(s, t)`, as
`FrameDiffuser.render_frame` does. Within a frame, the k step runs reuse the seed 0 condition latent and
the seed 0 initial noise, so the step count is the only difference to B0.

R_k < 1 means: changing 10 steps to k steps moves the output less than the model's own randomness does.

## Thresholds

Thresholds are multiples of the per frame seed floor: **0.5x, 1x, 2x**. Never a fixed number.

Oracle k at threshold m: the smallest k in {1, 2, 3, 4, 6, 8} with step effect <= m x seed floor of that
frame, or 10 if none.

**Validity rule.** FREEZE and BLUR must fail every threshold. A threshold (or any metric) under which
FREEZE or BLUR passes on more than 10% of a trajectory's frames is invalid for that trajectory and is
reported as such, not used.

## Decoder reference

For any claim about a decoder (TAESD, fine tuned tiny decoders, temporal decoders, TAA after a
decoder): the reference is **the full SD VAE decode of the same latent**
(`references.decoder_reference`). In closed loop each method has its own latent trajectory; every
frame is compared with the full VAE decode of that method's own latent at that frame. This removes
both the seed and the closed loop divergence from decoder claims.

## Temporal metrics (no ground truth needed)

On the valid pixels of the exact reprojection t-1 -> t (reference reprojection, `reproject.py`,
thresholds as in INTERFACES v1):

| Metric | Definition |
|---|---|
| flicker | mean over valid pixels of the mean over RGB of \|out_t - warp(out_{t-1})\| ([0, 1] scale) |
| tLPIPS | spatial LPIPS map (AlexNet) between out_t and warp(out_{t-1}), mean over valid pixels |
| flicker floor | flicker of the base colour (display encoded) itself: what bilinear resampling and view dependent changes of the albedo alone cost |

Flicker below the floor is not meaningful. FREEZE is reported on the temporal metrics too, as the
reminder that a low temporal error alone means nothing: a frozen frame has zero temporal error on a
static camera.

## Statistics

- Per frame values are stored raw (`frames.csv`); summaries give p10 / median / p90, never only means.
- Correlation: Spearman's rho of each geometry feature with oracle k (each threshold) and with R_3.
  95% interval from a moving block bootstrap over frames (block 10 frames, 2000 resamples), because
  consecutive frames are strongly correlated. A constant series gives no correlation (reported as nan).
- Features: fraction valid, fraction disoccluded, fraction out of bounds, mean and p95 motion (pixels),
  mean specular risk over valid pixels, depth edge density, camera translation (m) and rotation
  (degrees). Runtime residual and previous step count are controller state and do not exist in an
  open loop oracle: not measured.

## Latency

Only from the local RTX 3070 Laptop, fp16, 20 warm up frames dropped, median and p99 over at least 100
frames. Kaggle T4 timings are never reported next to them.
