# CONVENTIONS.md

Verified facts about FrameDiffuser inputs and behaviour. Each entry says where it was verified.
Status tags: **[V-code]** read in the submodule source, **[V-paper]** stated in arXiv 2512.16670v1,
**[V-run]** measured by us, **[OPEN]** not yet determined.

Submodule commit: `b39f9af5bd3171d53c1e1fd0fb4bec839346cbdc` ("Initial release", 2026-01-31).

## Corrections to PLAN.md Section 2

| Plan statement | What the code/paper says | Status |
|---|---|---|
| Scheduler is DPMSolver | Paper says "DPMSolver". The released `inference.py:915` builds **`UniPCMultistepScheduler`** from the SD 1.5 DDPM config. We follow the released code and note the discrepancy. | [V-code], [V-paper] |
| 10 steps | GUI default is 10 (`inference.py:1667`); the worker's fallback default is 20 (`inference.py:1104`). Paper says 10. We use 10. | [V-code], [V-paper] |
| Guidance scale 1.0 | Yes (`inference.py:1674`), so classifier free guidance is off: one UNet and one ControlNet pass per step, the negative prompt is unused. | [V-code] |
| LoRA weight file name | Not uniform: `controllora.safetensors` for Hillside and CityPark, `pytorch_lora_weights.safetensors` for the other four. `inference_configs.json` in the repo lists the wrong name for CityPark. | [V-run] (HF file listing) |
| Base model `runwayml/stable-diffusion-v1-5` | That HF repo now redirects (HTTP 307). The mirror `stable-diffusion-v1-5/stable-diffusion-v1-5` returns 200. Whether the redirect resolves for `from_pretrained` is checked in 0B. | [V-run] partly |
| Licence MIT | `LICENSE` file is MIT. | [V-code] |

## The nine Phase 0 questions

### 1. Depth encoding  **[OPEN]**
- The code never decodes depth. It loads `Depth_NNNN.png` with PIL `.convert("L")` (8 bit, single channel), resizes to 512x512 bilinear, maps to [-1, 1] (`inference.py:88-92`, `523`).
- The paper does not state the scale, near/far, or whether it is linear or inverse.
- Only hard constraint found: **sky is black in depth.** The sky mask is `basecolor < 10/255 AND depth < 10/255` (`gbuffer_masking_utils.py:56-61`, paper Eq. 2). A raw Unreal `SceneDepth` would be largest at the sky, so the exported depth is either inverted (near = bright) or sky is explicitly zeroed. Which one is unknown.
- Resolution plan: 0C perturbation test (near-bright versus far-bright, linear versus inverse) and visual check of the paper/project page G-buffer figures.

### 2. Normal encoding  **[OPEN]**
- Loaded as RGB PNG, bilinear resize, mapped to [-1, 1]. No decode anywhere in the code. Paper says only "Normals (3 channels)".
- The README says the buffers come from Unreal post process materials writing a Scene Texture to Emissive Color. Space (world or view), axis convention and remap are not stated.
- Resolution plan: 0C perturbation test (world versus camera space, `n*0.5+0.5` versus clamped, axis swaps for Unreal's Z-up left-handed frame).

### 3. Base colour, roughness, metallic  **[partly V-code]**
- Base colour: RGB PNG. Roughness, metallic: 8 bit grey (`.convert("L")`). Metallic is optional; missing means all black (`inference.py:526-529`). All mapped to [-1, 1].
- Colour space (sRGB or linear) is not stated in code or paper. **[OPEN]**, tested in 0C.

### 4. Sky mask rule  **[V-code]**
- `mask = all(basecolor < 10) & (depth < 10)` on 8 bit values. Where true, base colour is **replaced by the pixels of an "injection" image** (`fill_black_pixels_in_basecolor`).
- At inference the injection image defaults to the **ground truth `FinalImage` of the same frame** (`inference.py:950-953`, `538-545`), so stock inference needs ground truth for every frame of an outdoor scene unless `enable_injection` is false.
- Consequence for us: we have no ground truth. Use indoor scenes with no sky pixels (Sponza is open to the sky in places: check coverage), and run with injection disabled.

### 5. How frame 0 is supplied  **[V-code]**
- Frame 0 needs a **ground truth `FinalImage`**. It is used twice: as the ControlLoRA previous frame, and (with frame 0's own base colour) to compute frame 0's irradiance channel ("self irradiance", `inference.py:1026-1029`, `590-601`).
- From frame 1 on ("auto" mode) the previous *generated* frame and the previous frame's base colour are used.
- Consequence for us: our scenes have no ground truth frame. Candidates for 0C, to be compared: (a) a Blender Cycles/EEVEE render of frame 0, (b) base colour times a constant as a flat lit proxy, (c) black irradiance and a neutral image (training stage 1 used black irradiance per the paper). This is a real risk item and goes in the Gate 0 report.

### 6. Starting from a partially noised latent  **[V-code]**
- `pipeline.__call__` accepts `latents=` and multiplies by `scheduler.init_noise_sigma` (`pipeline.py:514-520`). It also accepts custom `timesteps=`/`sigmas=` if the scheduler supports them.
- There is no built in img2img path (no `strength`, no `add_noise` call). The loop always iterates over the full `scheduler.timesteps`.
- What is needed: our own loop in `fd_wrapper.py` (the submodule stays unedited) that sets the 10 step schedule, calls `scheduler.add_noise(z0, noise, t_start)`, and iterates the tail of the schedule. UniPC is multistep: when starting mid schedule its history (`model_outputs`, `lower_order_nums`, `_step_index`) must be initialised so the first step runs at order 1. To be verified numerically in Phase 3.

### 7. Resolution  **[V-code]**
- Inference is hard coded to **512x512**: every G-buffer transform resizes to (512, 512) (`inference.py:83, 89`) and previous frames are resized to 512x512 (`inference.py:1060`). Non square inputs are squashed, not cropped.
- 512x512 is therefore the native setting. We render 512x512 directly.

### 8. Sample sequences  **[V-code], [V-run]**
- **None ship.** The repo has no `data/` folder; the HF weights repo holds only `controlnet/` and LoRA files for the six environments (9.17 GB total). The paper releases no dataset.
- Consequence: 0B cannot run on a shipped sample. It runs on 0C output, as the plan allows.

### 9. Reusing the ControlLoRA latent as the start latent  **[V-code]**
- The ControlLoRA condition is `vae.encode(prev).latent_dist.sample() * scaling_factor` (`pipeline.py:486-487`), i.e. an ordinary scaled SD latent, the same space the denoiser works in. It is concatenated to the noisy latent on the channel axis (`model.py:283-291`; UNet `conv_in` has 8 input channels).
- So yes: with aligned conditioning the warped previous frame is encoded once and that latent serves both as ControlLoRA condition and as `z0` for `add_noise`. With unaligned conditioning plus a pixel space warp start, two encodes are needed (or a latent space warp).

## Other facts that affect our code

- **G-buffer tensor layout** [V-code]: 10 channels, order BaseColor(3), Normals(3), Depth(1), Roughness(1), Metallic(1), Irradiance(1), each in [-1, 1], shape (B, 10, 512, 512). A 10 channel tensor is passed through `prepare_image` untouched (`pipeline.py:411-412`).
- **Irradiance** [V-code]: `gray(final) / (gray(albedo) + 1e-6)` with Rec.601 luma weights (0.299, 0.587, 0.114) on 8 bit sRGB-encoded values as stored; where `gray(albedo) <= 0.01` it is set to 2.0; clamped to [0, 2], divided by 2, **quantised to 8 bit**, then mapped to [-1, 1]. It uses the *previous* output with the *previous* base colour (unaligned with the current frame).
- **A dead mask** [V-code]: `create_g_buffer_tensor` computes an `all_black_mask` under "Apply normals masking" (`inference.py:547-563`) and never uses it. Normals are not masked at inference.
- **Non determinism outside the generator** [V-code]: the ControlLoRA encode uses `latent_dist.sample()` without the pipeline generator, so it draws from the global torch RNG. The seed noise floor measurement must seed the global RNG too, and our wrapper should pass a generator (or use `.mode()`, which changes behaviour and would need to be flagged).
- **One generator for the whole sequence** [V-code]: stock inference creates one `torch.Generator` and reuses it across frames, so frame t's noise depends on how many frames came before. Our wrapper takes an explicit per frame seed.
- **Precision** [V-code]: default `fp16`; text encoder, VAE, ControlNet and UNet are all cast to fp16 (the comment in `pipeline.py` about a float32 VAE does not match `inference.py:912`).
- **Previous frame round trip** [V-code]: stock inference passes the previous output as an 8 bit PIL image. Our GPU tensor path skips that quantisation; this is a (tiny) deviation from stock behaviour to be quantified in 0B.
- **Training robustness** [V-paper]: the previous frame was trained with additive noise sigma ~ U(0, 0.2) and temporal offsets in {-2..2}, with 50% self generated frames in stage 3. Relevant to how much warp error the conditioning tolerates.
- **Prompts** [V-code]: each environment has a fixed prompt in `inference_configs.json`; negative prompt is irrelevant at guidance 1.0.

## Environment facts

- WSL2 Ubuntu 22.04.4, kernel 6.18, RTX 3070 Laptop 8 GB, driver 546.30, visible in WSL. [V-run]
- WSL is capped at 8 GB RAM, 4 cores, no swap by `C:\Users\<user>\.wslconfig`; host has 31.8 GB. May be tight for loading SD 1.5 + ControlNet; measured in 0B.
- The distro's systemd user session fails and cold starts time out; a background keep-alive is required (see CLAUDE.md).
- Nsight Compute counters under WSL2: **[OPEN]**, checked in Phase 6.
