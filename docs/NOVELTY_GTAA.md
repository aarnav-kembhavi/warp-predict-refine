# NOVELTY_GTAA.md: prior work on geometry guided temporal accumulation for diffusion G-buffer renderers

Search date 2026-11-21, web search only (about 8 queries), search snippets and secondary summaries; **no paper was
read in full**. Treat the verdict as provisional until someone reads the PDFs listed under "to read".

| Work | What it does for temporal stability | Closeness to GTAA (reprojection + validity + YCoCg clamp + blend, after the decoder) |
|---|---|---|
| FrameDiffuser (arXiv 2512.16670) | Autoregressive: ControlLoRA gets the previous frame's VAE latent; noise is injected into that history in training. Stability is learned inside the model. No post-hoc accumulation. | Different mechanism (learned conditioning, not pixel accumulation). It is our base model. |
| AlayaRenderer / AlayaRenderer-Flash (arXiv 2607.18703; Wan 2.1 video DiT, 4 step distilled) | Autoregressive streaming with history propagated across windows; distilled codecs. | Learned temporal context in a video model. No reprojection or TAA step found in the summaries. |
| RenderFlow (arXiv 2601.06928, Disney) | Single step flow matching from albedo; long videos condition on the last frame of the previous chunk; reference frames. | Learned chunk conditioning. No geometric reprojection found. |
| NVIDIA DiffusionRenderer (arXiv 2501.18590) | Video diffusion model, needs whole clips. | Not per-frame interactive; no accumulation. |
| RGB<->X (arXiv 2405.00666) and RGBX-Next (arXiv 2608.13929) | RGB<->X: per-frame, no temporal mechanism. RGBX-Next: video and stream forward/inverse rendering; temporal stability reported for the inverse (G-buffer estimation) side. | No post-hoc geometry-guided accumulation found. |
| **DAGS** (arXiv 2610.02567, AMD, Oct 2026) | Training-free temporal guidance on a frozen image DiT, geometry and appearance streams, small recurrent lighting stabiliser, "temporally stabilized generative rendering". | **Closest.** Same goal (stabilise a G-buffer driven generator without retraining). Mechanism seems to be inside the sampler plus a lighting stabiliser, not a pixel space TAA after decoding. Its claim that the geometry stream is stable and the inconsistency is in appearance/lighting agrees with our Gate A finding. Must be read. |
| Classic TAA / history clamping (Karis 2014 style; NVIDIA/Epic patents; "Frozen History", arXiv 2610.15752) | Reprojection, neighbourhood clamp (YCoCg), variance clip, exponential blend. | GTAA is this algorithm. The algorithm is not new; only its application as the stabiliser of a diffusion renderer, with exact depth reprojection from the renderer's own G-buffer, would be. |

Searches found no paper that applies G-buffer-guided TAA to a diffusion renderer's output. The search engine
returned nothing for that exact combination, which is weak evidence of absence (snippets only, two queries aimed at it).

**Verdict: PARTIAL OVERLAP.** The goal (temporal stability of G-buffer diffusion rendering) is crowded and DAGS targets it
directly; the specific mechanism (post-decoder geometry-aware TAA, measured against the same-history seed-floor
protocol, plus the finding that flicker sits in fine shading) is not found in the sources seen. The algorithm itself is
standard TAA, so the paper claim, if any, is a measurement claim ("a TAA pass after the decoder beats learned
temporal fixes at this task and is nearly free"), not an algorithmic one. Our own D2 result (temporal decoder loses to
VAE + TAA) is the evidence. CLAIMS.md is not marked dead.

To read in full before any paper claim: DAGS 2610.02567, AlayaRenderer-Flash 2607.18703, RGBX-Next 2608.13929, Frozen History 2610.15752.
