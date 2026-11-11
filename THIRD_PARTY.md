# Third party components

None of the components below is redistributed in this repository. Code is pulled in as a git
submodule or installed with pip; weights and assets are downloaded by scripts into gitignored
folders. Each keeps its own licence. Check each licence yourself before redistributing anything.

| Component | How we get it | Licence | Notes |
|---|---|---|---|
| **FrameDiffuser** code (Beisswenger, Dihlmann, Lensch) | git submodule `third_party/FrameDiffuser`, `github.com/cgtuebingen/FrameDiffuser`, commit `b39f9af` | MIT (its `LICENSE` file) | Never edited in place. Derived in part from control-lora-v3 (MIT). Paper: arXiv 2512.16670. |
| **FrameDiffuser pretrained weights** (ControlNet + ControlLoRA per environment) | `scripts/download_weights.sh` from `huggingface.co/Obeisswenger/FrameDiffuser-Models` | **None declared.** The Hugging Face repo has no licence field and no model card (checked 2026-11-12) | We use them for research only and never redistribute them. Ask the authors before shipping anything derived from them. Outputs of these weights also fall under the Stable Diffusion 1.5 licence below. |
| **Stable Diffusion 1.5** (text encoder, VAE, UNet) | downloaded by `diffusers` from `huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5` | CreativeML Open RAIL-M (repo licence tag `creativeml-openrail-m`) | The licence's use based restrictions apply to everything that runs through the model, including our outputs. |
| **LPIPS** | pip package `lpips` (and AlexNet weights from torchvision) | BSD 2-Clause (PerceptualSimilarity repo) | Metric only. |
| **Scene assets** | `scripts/fetch_assets.py` | see `docs/ASSETS.md` | Renders of an asset may be published only if `docs/ASSETS.md` says its licence allows it, with the stated attribution. |
| Python packages (PyTorch, diffusers, transformers, CuPy, ...) | `requirements.txt` | their own licences | Not vendored. |

If you cite results from this repository, also cite FrameDiffuser:

```
@article{beisswenger2025framediffuser,
  title={FrameDiffuser: G-Buffer-Conditioned Diffusion for Neural Forward Frame Rendering},
  author={Beisswenger, Ole and Dihlmann, Jan-Niklas and Lensch, Hendrik},
  journal={arXiv preprint arXiv:2512.16670},
  year={2025}
}
```
