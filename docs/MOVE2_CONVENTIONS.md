# MOVE2_CONVENTIONS.md: RGB<->X input conventions, from the official repository only (Closeout step 2a)

Source: https://github.com/zheng95z/rgbx (branch main), files downloaded 2026-11-21 and read; line numbers below were counted on the downloaded copies
(x2rgb/load_image.py, x2rgb/gradio_demo_x2rgb.py, rgb2x/gradio_demo_rgb2x.py, rgb2x/pipeline_rgb2x.py, x2rgb/pipeline_x2rgb.py, README.md). Nothing here was chosen by looking at gate metrics or output quality.

## What the official code and README fix

| channel | official convention | where |
|---|---|---|
| albedo | LDR input is decoded with `image**2.2` (plain 2.2 power, not the piecewise sRGB curve) and lies in [0,1]; EXR is used as is (linear) with clamp. The tensor the pipeline sees is therefore LINEAR albedo in [0,1]. | x2rgb/load_image.py:87-88 (`from_srgb`), x2rgb/gradio_demo_x2rgb.py:45, 51 |
| normal | LDR: value v in [0,1] -> `v*2-1`, then L2 normalised per pixel (so the PNG encoding is n*0.5+0.5); EXR: raw values L2 normalised; no gamma. Unit vectors in [-1,1]. The model's own display undoes the encoding with `*0.5+0.5`. | load_image.py:91-94, 117-118; gradio_demo_x2rgb.py:56, 62, 153 |
| roughness, metallic | [0,1] (clamp), no gamma, each given as its own 3 channel image; the demo checkpoint predicts them separately (README). | gradio_demo_x2rgb.py:67, 73, 78, 84; README |
| irradiance | LDR: `**2.2`, clamp [0,1]; EXR: `load_exr_image(tonemapping=True, clamp=True)` = exposure scaling so that the log-mean luminance becomes 0.18 (`lp = Y * 0.18 / lum_mean`), then clamp [0,1]. Not VAE encoded; bilinearly downsampled to latent size inside the pipeline. | load_image.py:98-116, gradio_demo_x2rgb.py:89-91, 97-99; pipeline_x2rgb.py (irradiance handling) |
| missing channel | zero LATENTS (not zero pixels); irradiance missing = 3 zero channels. | pipeline_x2rgb.py |
| output | gamma encoded with `pow(1/2.2)` (display space); scheduler DDIM, rescale_betas_zero_snr, trailing. | pipeline_x2rgb.py postprocess, gradio_demo_x2rgb.py:22-24 |
| RGB -> X normal | prompt text "Camera-space Normal": the only space statement in the repository. | rgb2x/gradio_demo_rgb2x.py:69 |
| RGB -> X albedo | gamma `pow(1/2.2)` applied to albedo and irradiance outputs only (display encoded, inverse of the `**2.2` input decode). | rgb2x/pipeline_rgb2x.py:802-805 |

Run 1 already passed linear albedo, roughness and metallic in the right form; those channels are unchanged in the Closeout rerun. What changes: normals (below), irradiance (config ii), and the irradiance/albedo definitions are now documented.

## What the official code and README do NOT fix

Normal axis directions (+X/+Y/+Z meaning, OpenGL vs OpenCV, handedness) and whether the space is camera or world beyond the single prompt string; irradiance units and scale (the loader normalises exposure per image); roughness parameterisation. The repository has no axis flip anywhere.

## Pre-registered procedure for the normal axes (written and committed BEFORE it is run; it uses the official RGB -> X model, not the X -> RGB outputs and not any gate metric)

The official RGB -> X pipeline predicts "Camera-space Normal" for a photo. Our camera-space normals are known exactly: n_cv = R_w2c n_world in the OpenCV camera frame (+X right, +Y down, +Z forward). The convention of the model's normal axes is then the diagonal sign matrix S in {+1,-1}^3 (applied componentwise) for which S * n_cv best matches the model's own prediction.
1. Input photos: the lit Cycles reference image of frame 0 of each of the three interior trajectories (`data/seq/bistro_interior/<traj>/reference/00000.npy`, linear, times the exposure in meta.json, sRGB encoded to 8 bit, passed through the official LDR path `load_ldr_image(from_srgb=True)`), official preprocessing and call of `rgb2x/gradio_demo_rgb2x.py` (DDIM, 50 steps, prompt "Camera-space Normal", `required_aovs=["normal"]`, seed 0).
2. Decode: predicted n = 2*v - 1 (v = output in [0,1], inverse of the loader's `*2-1`, matching the demo's `*0.5+0.5` display), renormalised.
3. Score: for each of the 8 sign matrices S, the median over covered pixels (depth > 0 in our G-buffer) of the cosine between predicted n and S * n_cv; also the mean. Per image, then the three images pooled by median of the three scores.
4. Decision: take the S with the highest pooled median cosine; accept it only if (a) it is the best on all three images and (b) its pooled median cosine exceeds the second best by at least 0.10 and is itself >= 0.3. If any condition fails the normal convention is undetermined and Move 2 is reported "no valid test" (no guessing by outcome).
This procedure is fixed; whatever S comes out is used for every Closeout X -> RGB run, in both configurations.

Albedo for exploratory 2d: the albedo predicted by RGB -> X from an output frame (`required_aovs=["albedo"]`, DDIM, 30 steps, prompt "Albedo (diffuse basecolor)", seed 0, official preprocessing), taken as linear by applying `**2.2` to the pipeline output (inverse of the output gamma `pow(1/2.2)`).

## Result of the preregistered normal-axis procedure (Kaggle T4, kernel `wpr-cl-conv`; `runs/kaggle/cl-conv/runs/rgbx_conv/conv_result.json`, copy `docs/m2/rgbx_conv_result.json`)

RGB -> X (50 steps, seed 0) on the Cycles lit frame 0 of the three interior trajectories (fast_turn and slow_forward share their first pose, so there are two distinct views); median cosine between the predicted normal and S * (our OpenCV camera space normal), covered pixels:

| S (x, y, z) | fast_turn | slow_forward | static | pooled median |
|---|---|---|---|---|
| **(1, -1, -1)** | **0.985** | **0.985** | **0.972** | **0.985** |
| (-1, -1, -1) | 0.832 | 0.832 | 0.688 | 0.832 |
| (1, -1, 1) | 0.445 | 0.445 | 0.348 | 0.445 |
| the other five | below 0.13 or negative | | | |

Accepted by the preregistered rule: best on all three images, margin to the second best 0.153 (>= 0.10), best score 0.985 (>= 0.3). **Convention: n_model = diag(1, -1, -1) n_OpenCV_camera**, i.e. camera space with +X right, +Y up, +Z toward the viewer (the OpenGL camera frame).
This is the same sign pattern that Move 2 run 1 assumed (`scripts/rgbx_render.py`, `n_cv * [1, -1, -1]`), so the normal input of run 1 was already in the model's convention; the normal confound named after run 1 did not exist. The Closeout rerun (i) therefore tests reproducibility with the corrected-and-verified convention rather than a changed input.
Deviation logged: the RGB -> X input was 512 x 512 as is (the official demo resizes the long side to 1000).
