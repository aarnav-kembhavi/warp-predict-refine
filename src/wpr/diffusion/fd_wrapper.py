"""Thin wrapper around FrameDiffuser: GPU tensors in, GPU tensors out, no file I/O.

The submodule is not edited. Model loading mirrors `third_party/FrameDiffuser/inference.py`
(`InferenceWorker.setup_pipeline`); the denoising loop mirrors `pipeline.py` for the only setting
FrameDiffuser uses (guidance scale 1.0, so no classifier free guidance, batch size 1).
`scripts/check_stock_equivalence.py` checks that this loop reproduces the stock pipeline.

Known, deliberate differences from stock inference (see docs/CONVENTIONS.md):
- the ControlLoRA VAE encode draws from the per frame generator instead of the global RNG;
- each frame gets its own seeded generator instead of one generator shared by the whole sequence.
"""

from __future__ import annotations

import json
import os

import torch

from .profiler import StageTimer

DEFAULT_BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
ADAPTER_NAME = "gbuffer"

_NULL_TIMER = StageTimer(enabled=False)


def find_lora_file(env_dir: str) -> str:
    """The ControlLoRA file name differs between released environments."""
    for name in ("controllora.safetensors", "pytorch_lora_weights.safetensors"):
        p = os.path.join(env_dir, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no ControlLoRA weights in {env_dir}")


class FrameDiffuser:
    def __init__(
        self,
        env_dir: str,
        prompt: str,
        base_model: str = DEFAULT_BASE_MODEL,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        # Imported here so that the rest of the package works without the submodule on the path.
        from diffusers import AutoencoderKL, DDPMScheduler, UniPCMultistepScheduler
        from transformers import AutoTokenizer, CLIPTextModel

        from model import ControlNetModelEx, UNet2DConditionModelEx
        from pipeline import StableDiffusionDualControlPipeline

        self.device = torch.device(device)
        self.dtype = dtype
        self.prompt = prompt

        tokenizer = AutoTokenizer.from_pretrained(base_model, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder").eval()
        text_encoder.to(device=self.device, dtype=dtype)
        vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae").eval()
        vae.to(device=self.device, dtype=dtype)

        unet = UNet2DConditionModelEx.from_pretrained(base_model, subfolder="unet")
        unet = unet.add_extra_conditions([ADAPTER_NAME]).eval()

        controlnet_path = os.path.join(env_dir, "controlnet")
        with open(os.path.join(controlnet_path, "config.json")) as f:
            cn_cfg = json.load(f)
        controlnet = ControlNetModelEx.from_pretrained(
            controlnet_path,
            cross_attention_dim=cn_cfg.get("cross_attention_dim", 768),
            gbuffer_channels=cn_cfg.get("gbuffer_channels", 10),
        ).eval()
        controlnet.to(device=self.device, dtype=dtype)

        scheduler = UniPCMultistepScheduler.from_config(
            DDPMScheduler.from_pretrained(base_model, subfolder="scheduler").config
        )

        self.pipe = StableDiffusionDualControlPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            controlnet=controlnet,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        )
        self.pipe.load_lora_weights(find_lora_file(env_dir), adapter_name=ADAPTER_NAME)
        if hasattr(self.pipe.unet, "set_adapter"):
            self.pipe.unet.set_adapter(ADAPTER_NAME)
        self.pipe.unet.to(device=self.device, dtype=dtype)
        self.pipe.set_progress_bar_config(disable=True)

        self.vae = self.pipe.vae
        self.unet = self.pipe.unet
        self.controlnet = self.pipe.controlnet
        self.scheduler = self.pipe.scheduler
        self.vae_scaling = self.vae.config.scaling_factor

        with torch.no_grad():
            # Guidance scale is 1.0, so only the positive prompt embedding is ever used.
            self.prompt_embeds, _ = self.pipe.encode_prompt(prompt, self.device, 1, False)
        self.unet.set_extra_condition_scale(1.0)

    # ---------------------------------------------------------------- VAE

    @torch.no_grad()
    def encode_image(self, image01: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """(1, 3, H, W) in [0, 1] -> scaled latent (1, 4, H/8, W/8). Samples the posterior, as stock does."""
        x = (image01.to(device=self.device, dtype=self.vae.dtype) * 2.0 - 1.0)
        return self.vae.encode(x).latent_dist.sample(generator=generator) * self.vae_scaling

    @torch.no_grad()
    def decode_latent(self, latents: torch.Tensor) -> torch.Tensor:
        """Scaled latent -> (1, 3, H, W) float32 in [0, 1]."""
        x = self.vae.decode(latents.to(self.vae.dtype) / self.vae_scaling, return_dict=False)[0]
        return (x.float() / 2.0 + 0.5).clamp(0.0, 1.0)

    # ---------------------------------------------------------------- denoising

    def initial_noise(self, generator: torch.Generator, height: int = 512, width: int = 512) -> torch.Tensor:
        from diffusers.utils.torch_utils import randn_tensor

        shape = (1, 4, height // 8, width // 8)
        return randn_tensor(shape, generator=generator, device=self.device, dtype=self.prompt_embeds.dtype)

    @torch.no_grad()
    def denoise(
        self,
        gbuffer: torch.Tensor,
        cond_latent: torch.Tensor,
        num_steps: int,
        latents: torch.Tensor,
        timer: StageTimer = _NULL_TIMER,
    ) -> torch.Tensor:
        """Full `num_steps` schedule starting from `latents` (unit variance noise for a from-noise run).

        gbuffer: (1, 10, H, W) in [-1, 1]. cond_latent: ControlLoRA condition, scaled latent.
        """
        sched = self.scheduler
        sched.set_timesteps(num_steps, device=self.device)
        latents = latents * sched.init_noise_sigma
        cond = gbuffer.to(dtype=self.controlnet.dtype)
        embeds = self.prompt_embeds
        extra = [cond_latent.to(self.unet.dtype)]

        for t in sched.timesteps:
            model_in = sched.scale_model_input(latents, t)
            with timer.stage("controlnet"):
                down, mid = self.controlnet(
                    model_in.to(self.controlnet.dtype),
                    t,
                    encoder_hidden_states=embeds.to(self.controlnet.dtype),
                    controlnet_cond=cond,
                    conditioning_scale=1.0,
                    return_dict=False,
                )
            with timer.stage("unet"):
                down = [d.to(self.unet.dtype) for d in down]
                mid = mid.to(self.unet.dtype)
                noise_pred = self.unet(
                    model_in.to(self.unet.dtype),
                    t,
                    encoder_hidden_states=embeds.to(self.unet.dtype),
                    extra_conditions=extra,
                    controlnet_down_block_res_samples=down,
                    controlnet_mid_block_res_sample=mid,
                    return_dict=False,
                )[0]
            with timer.stage("scheduler"):
                latents = sched.step(noise_pred, t, latents, return_dict=False)[0]
        return latents

    @torch.no_grad()
    def render_frame(
        self,
        gbuffer: torch.Tensor,
        prev_image01: torch.Tensor,
        num_steps: int,
        seed: int,
        timer: StageTimer = _NULL_TIMER,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Baseline frame: from noise, conditioned on the (unaligned) previous image.

        Returns (image (1, 3, H, W) float32 in [0, 1], final latent).
        """
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        with timer.stage("vae_encode"):
            cond_latent = self.encode_image(prev_image01, generator=gen)
        with timer.stage("noise_init"):
            noise = self.initial_noise(gen, gbuffer.shape[-2], gbuffer.shape[-1])
        latents = self.denoise(gbuffer, cond_latent, num_steps, noise, timer)
        with timer.stage("vae_decode"):
            image = self.decode_latent(latents)
        return image, latents
