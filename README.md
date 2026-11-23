# Warp, Predict, Refine (WPR)

Course project (CGVR + PAGP): can the rasterizer's exact geometry make a G-buffer diffusion renderer
([FrameDiffuser](https://github.com/cgtuebingen/FrameDiffuser), SD 1.5 + ControlNet + ControlLoRA) cheaper and more stable?
Most of the work ended as measurements and negative results (what the model uses, step count vs seed noise, where the
flicker lives, a TensorRT/CUDA speed stack); start with `docs/CLAIMS.md` and `docs/ALL_RESULTS.md`.

## Layout

```
src/wpr/           camera, G-buffer conversion, reprojection, FrameDiffuser wrapper, metrics, CUDA op wrappers
kernels/           reprojection, fused TAA/GTAA, tile rasterizer (CUDA), NSIGHT.md and BENCH.md
scripts/           one entry point per experiment (oracle_v2.py, move1_*.py, revision_*.py, codec_*.py, kaggle_launch.py ...)
configs/           one YAML per experiment
tests/             geometry, metrics, kernels, rasterizer tests
docs/              plan, conventions, gates and preregistrations (GATES.md, PREREG_*.md), results (*_RESULTS.md), CLAIMS.md
docs/*_csv/        CSVs behind the tables of the revision and codec results
paper/             main.tex and figs/ (figure scripts: scripts/paper_figs/)
third_party/       FrameDiffuser submodule (never edited)
runs/, data/       outputs and inputs, git-ignored; every run writes runs/<timestamp>_<name>/ (config, commit, frames.csv, summary.json)
```

## Environment (what the results were produced with)

- Linux or WSL2 Ubuntu 22.04, NVIDIA driver 546.30 (CUDA 12 capable), RTX 3070 Laptop 8 GB (fp16 inference needs about 5 GB).
- Python 3.10 in a conda env named `wpr`; torch 2.5.1+cu121, torchvision 0.20.1, diffusers 0.39.0, transformers 4.57.6,
  peft 0.21.2, accelerate 1.15.0, lpips 0.1.4, numpy 2.2.6. Custom CUDA kernels are built with nvcc 12.1 (see `scripts/wsl_cuda_env.sh`).
  TensorRT 10.9.0.34 (optional, `requirements-extra.txt`). Blender 4.2.3 LTS for G-buffer export. Kaggle T4 for the heavy runs.

```bash
git clone --recurse-submodules <repo-url> && cd <repo> && git checkout dev
bash scripts/setup_miniforge.sh        # Miniforge + env "wpr" (Python 3.10), no sudo
bash scripts/install_deps.sh           # pip install -r requirements.txt, then this package
bash scripts/wsl_run.sh python -m pytest          # most tests need no weights; GPU tests are marked `gpu`
```

`scripts/wsl_run.sh <command>` runs a command inside the env with the submodule on the path.
Do not give WSL more than about half of your RAM (`memory=12GB` in `.wslconfig`); a large VM starves Windows during long jobs.

## Weights and scenes (links, nothing is in the repo)

- FrameDiffuser weights (Hillside indoor, DowntownWest outdoor): <https://huggingface.co/Obeisswenger/FrameDiffuser-Models>, fetched by
  `bash scripts/download_weights.sh Hillside DowntownWest` into `~/wpr_models`. Stable Diffusion 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`) downloads on first use.
- Scene: Amazon Lumberyard Bistro (CC BY 4.0, <https://developer.nvidia.com/orca/amazon-lumberyard-bistro>): `bash scripts/wsl_run.sh python scripts/fetch_assets.py bistro`.
  Licences and the retired Sponza scene: `docs/ASSETS.md`, `THIRD_PARTY.md`.
- Fine tuned tiny decoder checkpoints (`*.gdec`) are not in the repo; retrain with `scripts/gdec_train.py` (see `docs/MOVE1_RESULTS.md`, `docs/REVISION_RESULTS.md` E4).

## Export G-buffers (sequence packs)

```bash
bash scripts/setup_blender.sh                     # portable Blender 4.2
bash scripts/render_standard_pack.sh              # Bistro interior: slow_forward, fast_turn, static, 150 frames -> data/seq/bistro_interior
bash scripts/render_ext_pack.sh                   # Bistro exterior street view, same three trajectories
```

Format: `docs/INTERFACES.md`. Conventions and the protocol of every metric: `docs/CONVENTIONS.md`, `docs/EVAL_PROTOCOL.md`.

## Reproduce one run end to end

```bash
# 12 frame smoke of the same history oracle (B0, seed floor, step effects, FREEZE/BLUR) on the interior fast turn
bash scripts/wsl_run.sh python scripts/oracle_v2.py configs/m2_oracle_bistro_int.yaml --trajectory fast_turn --frames 12
# result: runs/<timestamp>_m2_oracle_bistro_int_fast_turn/{config.yaml,commit.txt,frames.csv,summary.json,analysis.json}
```

Other entry points: `scripts/revision_job.py` (multi seed floors, DISTS, closed loop fast configuration), `scripts/codec_job_e78.py` and `codec_job_e9.py`
(codec floor, frozen history, closed loop ablation), `scripts/move1_eval.py`, `scripts/move1_latency.py` (local 3070 timings only), `scripts/gate_a_demod.py`.

## Kaggle jobs

Put your accounts in `.env` (copy `.env.example`; never commit it). The launcher ships the working tree with the job and mounts private datasets you create
(`wpr-pack-v2` etc., see `scripts/kaggle_dataset.py`); each account allows two concurrent GPU sessions, queued ones included.

```bash
python scripts/kaggle_launch.py push  --account 1 --name my-exp --dataset wpr-pack-v2 --cmd "python scripts/oracle_v2.py configs/m2_oracle_bistro_int.yaml --trajectory fast_turn"
python scripts/kaggle_launch.py status --account 1 --name my-exp
python scripts/kaggle_launch.py fetch  --account 1 --name my-exp      # -> runs/kaggle/my-exp/
```

Kaggle numbers are for fidelity only; latency is measured on one local GPU only.

## Where results land

`runs/` (local, ignored) -> summarised in `docs/*_RESULTS.md`, `docs/CLAIMS.md`, CSVs in `docs/revision_csv/` and `docs/codec_csv/`; preregistrations in `docs/PREREG_*.md` and `docs/GATES.md`
were committed before the runs they govern and are never edited. Open work: `NOTES_FOR_COLLABORATOR.md`.

## Licence

Our code is MIT (`LICENSE`). Third party code, weights and scenes keep their own licences (`THIRD_PARTY.md`, `docs/ASSETS.md`).
