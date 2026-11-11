# Warp, Predict, Refine

Geometry guided compute reduction for G-buffer diffusion rendering. A semester project for two
courses: CGVR (computer graphics and visualisation) and PAGP (parallel architectures and GPU programming).

**Status: early work. No results are claimed.** Phase 0 (setup and baseline measurements) is done,
and its gate is under review. See `docs/GATES.md` for where things stand.

## What this is

[FrameDiffuser](https://github.com/cgtuebingen/FrameDiffuser) turns a rasterized G-buffer (depth,
normals, base colour, roughness, metallic) into a lit frame. It uses Stable Diffusion 1.5 with a
ControlNet and a ControlLoRA, runs 10 denoising steps from noise every frame, and conditions on its
own previous output.

This project asks whether the rasterizer's exact geometry can make that cheaper:

1. Reproject the previous output into the current view using exact depth and camera motion.
2. Mark which pixels are still valid.
3. Start denoising from the warped frame instead of from noise, and run fewer steps.
4. Choose the step count per frame from geometry statistics that exist before diffusion runs.

The research question is whether geometry predicts how many denoising steps a frame needs. It
might not; a negative answer is also a result.

- `PLAN.md`: phases, hypotheses, gates.
- `TEAM_PLAN.md`: who owns what, the shared benchmark, how to propose ideas.
- `docs/CONVENTIONS.md`: verified facts about FrameDiffuser's inputs.
- `docs/INTERFACES.md`: frozen data formats and function signatures between tracks.

## Hardware

- An NVIDIA GPU with at least 6 GB of VRAM to run the diffusion model. fp16 inference at 512x512 needed 4.95 GB on an RTX 3070 Laptop GPU.
- The geometry and kernel work (rasterizer, reprojection) needs well under 1 GB.
- Linux or WSL2 (Ubuntu 22.04), CUDA 12 capable driver.
- About 15 GB of disk for weights and the base model, plus space for assets (see `docs/ASSETS.md`).

## Setup (WSL2 or Linux)

```bash
git clone --recurse-submodules https://github.com/<owner>/warp-predict-refine.git
cd warp-predict-refine
bash scripts/setup_miniforge.sh        # Miniforge in ~/miniforge3, env "wpr" (Python 3.10), no sudo
bash scripts/install_deps.sh           # PyTorch cu121 build + requirements.txt + this package
bash scripts/wsl_run.sh python -m pytest
bash scripts/wsl_run.sh python scripts/smoke_test.py   # prints GPU, VRAM, seconds per frame
```

`scripts/wsl_run.sh <command>` runs any command inside the env with the FrameDiffuser submodule on
the path.

## Weights and assets

Nothing below is in the repository; scripts fetch it into gitignored folders.

```bash
bash scripts/download_weights.sh Hillside DowntownWest   # FrameDiffuser weights -> ~/wpr_models
# Stable Diffusion 1.5 is downloaded by diffusers on first use (~/.cache/huggingface)
bash scripts/setup_blender.sh                            # portable Blender 4.2 for G-buffer export
bash scripts/wsl_run.sh python scripts/fetch_assets.py   # scenes -> data/assets/ (see docs/ASSETS.md)
```

Read `THIRD_PARTY.md` and `docs/ASSETS.md` before publishing anything rendered with these. The
FrameDiffuser weights declare no licence; Stable Diffusion 1.5 is under CreativeML Open RAIL-M.

## Repository layout

```
src/wpr/raster/      camera, G-buffer conversion (Track G: rasterizer kernels)
src/wpr/reproject/   reprojection and validity (Track G)
src/wpr/diffusion/   FrameDiffuser wrapper, profiler (Track D)
src/wpr/eval/        metrics (Track E)
src/wpr/control/     step count controllers (Track E)
scripts/             one entry point per experiment
configs/             one YAML per experiment
docs/                conventions, gates, results, interfaces
results/<person>/    small per run JSON files (runs/ itself is never committed)
third_party/         FrameDiffuser submodule, never edited
```

## Licence

Our code is MIT (`LICENSE`). Third party code, weights and assets keep their own licences
(`THIRD_PARTY.md`, `docs/ASSETS.md`).
