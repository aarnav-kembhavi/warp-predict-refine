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

## DAGS read in full (Closeout step 6a, 2026-11-21)

Source: the arXiv HTML rendering of 2610.02567 v1 (full body: method, experiments, limitations) and the abstract page. The PDF returned no extractable text and was not read; tables and equations are from the HTML and may differ from the final PDF. The text was read by a fetch agent that quoted it; I did not read it myself.

Karthik Mohan Kumar, Damian Andrysiak, Pedro Antonio Pena, Kunal Tyagi, Rama Harihara (AMD), SIGGRAPH Asia 2026 Technical Communications, 5 pages. DAGS steers a frozen Flux.2-Klein 4B MMDiT with a geometry stream (depth, normals) and an appearance stream (albedo, a raw 1-spp path traced frame, and a relit prior), injected as per-layer residuals (< 10M trainable parameters).
For temporal stability it has two parts: (a) a small recurrent lighting stabiliser that demodulates the 1-spp frame by albedo, denoises the illumination in log space, and blends it with the backward-warped (G-buffer motion field) previous stabilised illumination under a validity mask, a coarse facetised lighting proxy that is fed to the DiT; (b) a training-free guidance term inside the sampling loop, x_hat <- x_hat + lambda(sigma) M (W(x_{t-1}) - x_hat), a masked blend toward the one reprojected previous frame on low-noise steps (the paper is ambiguous whether this acts on latents or decoded frames).
Its inputs are ground truth G-buffers plus a noisy 1-spp frame from the same path tracer, i.e. it is a denoiser-like renderer, not a G-buffer-only generator. Its evaluation compares against Intel OIDN and RGB<->X only (PSNR, LPIPS, tLP, E_warp); FrameDiffuser, TAA and post-hoc accumulation filters are not compared. It claims 2.5 to 8x lower temporal LPIPS than those baselines. It states that flicker is dominated by noisy appearance inputs, that geometry streams contribute little (argued from determinism, not measured), and that high-frequency detail and specular highlights still flicker; it names fast camera motion and heavy disocclusion as failure cases of its reprojection. It has no experiment that splits flicker by source or frequency band.

How our work differs: we use a G-buffer-only autoregressive renderer (FrameDiffuser), no noisy path traced input; our stabiliser is a pixel space exponential accumulation after the decoder (plain TAA and GTAA), not inside sampling and not on illumination only; we measure where the flicker is (Gate A: albedo x smooth shading explains 96 to 99% of the image but 60 to 70% of the flicker is fine scale shading; the same decomposition fails on RGB<->X, CLAIMS S6) and we compare against plain TAA with a same-history protocol and a seed-noise floor. Overlap: same goal, G-buffer reprojection with a validity mask, a blend toward the previous frame, and the observation that lighting/appearance rather than geometry carries the flicker.
Verdict unchanged: **partial overlap**. The novelty of GTAA as a method claim is nil (standard TAA, and it lost to plain TAA); the measurement claims (flicker localisation, protocol, negative results) are not in DAGS. AlayaRenderer-Flash, RGBX-Next and Frozen History remain unread (snippets only).
