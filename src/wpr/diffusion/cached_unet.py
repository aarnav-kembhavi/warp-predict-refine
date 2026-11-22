"""Manual UNet / ControlNet forward passes with a deep feature cache. EXPLORATORY.

SD 1.5 layout: conv_in, 4 down blocks, mid, 4 up blocks. The skip stack is
[conv_in, d0r1, d0r2, d0ds, d1r1, d1r2, d1ds, d2r1, d2r2, d2ds, d3r1, d3r2]; up block 3 uses
(d0r2, d0r1, conv_in) and the output of up block 2 (640 channels at latent resolution).

  full     the whole network. Returns the prediction and the cache = output of up block 2.
  shallow  conv_in, the resnets and attentions of down block 0, up block 3, with the deep feature
           taken from a cache (DeepCache, Ma et al. 2024, branch 0). The cache can come from an
           earlier step of the same frame, or from the previous frame warped along the reprojection.

The ControlNet has the matching shallow pass: its first three residuals need only its conv_in, the
condition embedding and down block 0.
"""

from __future__ import annotations

import torch


def _temb(model, sample, t):
    ts = t if torch.is_tensor(t) else torch.tensor([t], device=sample.device)
    ts = ts.reshape(-1).expand(sample.shape[0]).to(sample.device)
    dtype = model.time_embedding.linear_1.weight.dtype
    return model.time_embedding(model.time_proj(ts).to(dtype))


def _down0(block, h, emb, ehs):
    """Resnets and attentions of a CrossAttnDownBlock2D, without its downsampler."""
    res = ()
    for resnet, attn in zip(block.resnets, block.attentions):
        h = resnet(h, emb)
        h = attn(h, encoder_hidden_states=ehs, return_dict=False)[0]
        res += (h,)
    return h, res


def controlnet_forward(cn, x, t, ehs, cond, shallow: bool = False):
    dtype = cn.time_embedding.linear_1.weight.dtype
    x, ehs, cond = x.to(dtype), ehs.to(dtype), cond.to(dtype)
    emb = _temb(cn, x, t)
    h = cn.conv_in(x) + cn.controlnet_cond_embedding(cond)
    if shallow:
        _, r = _down0(cn.down_blocks[0], h, emb, ehs)
        res = (h,) + r
        return [blk(s) for s, blk in zip(res, cn.controlnet_down_blocks)], None
    res = (h,)
    for blk in cn.down_blocks:
        if getattr(blk, "has_cross_attention", False):
            h, r = blk(hidden_states=h, temb=emb, encoder_hidden_states=ehs)
        else:
            h, r = blk(hidden_states=h, temb=emb)
        res += r
    h = cn.mid_block(h, emb, encoder_hidden_states=ehs)
    return [blk(s) for s, blk in zip(res, cn.controlnet_down_blocks)], cn.controlnet_mid_block(h)


def unet_forward(unet, x, t, ehs, extra, cn_down, cn_mid=None, cache: torch.Tensor | None = None):
    """cache None -> full pass, returns (eps, new cache). cache given -> shallow pass, returns (eps, cache)."""
    dtype = unet.conv_in.weight.dtype
    x = torch.cat([x, extra], dim=1).to(dtype)
    ehs = ehs.to(dtype)
    emb = _temb(unet, x, t)
    h = unet.conv_in(x)
    if cache is not None:
        _, r = _down0(unet.down_blocks[0], h, emb, ehs)
        res = [s + c.to(dtype) for s, c in zip((h,) + r, cn_down[:3])]
        out = unet.up_blocks[3](hidden_states=cache.to(dtype), temb=emb, res_hidden_states_tuple=tuple(res),
                                encoder_hidden_states=ehs)
    else:
        res = (h,)
        for blk in unet.down_blocks:
            if getattr(blk, "has_cross_attention", False):
                h, r = blk(hidden_states=h, temb=emb, encoder_hidden_states=ehs)
            else:
                h, r = blk(hidden_states=h, temb=emb)
            res += r
        res = tuple(s + c.to(dtype) for s, c in zip(res, cn_down))
        h = unet.mid_block(h, emb, encoder_hidden_states=ehs) + cn_mid.to(dtype)
        for i, blk in enumerate(unet.up_blocks):
            n = len(blk.resnets)
            skips, res = res[-n:], res[:-n]
            if i == 3:
                cache = h
            if getattr(blk, "has_cross_attention", False):
                h = blk(hidden_states=h, temb=emb, res_hidden_states_tuple=skips, encoder_hidden_states=ehs)
            else:
                h = blk(hidden_states=h, temb=emb, res_hidden_states_tuple=skips)
        out = h
    out = unet.conv_out(unet.conv_act(unet.conv_norm_out(out)))
    return out, cache


@torch.no_grad()
def denoise_plan(fd, gbuffer, cond_latent, num_steps: int, noise, plan: str, prev_caches=None, warp_fn=None):
    """`num_steps` schedule from noise. plan[i] in:
      F  full step (ControlNet + UNet), refreshes the cache
      S  shallow step with the cache of the last F of this frame
      X  shallow step with the cache of the nearest full step of the previous frame, warped by warp_fn
    Returns (latents, caches per step). A step with no cache available falls back to F."""
    sched = fd.scheduler
    sched.set_timesteps(num_steps, device=fd.device)
    lat = noise.to(fd.prompt_embeds.dtype) * sched.init_noise_sigma
    cond = gbuffer.to(fd.controlnet.dtype)
    ehs = fd.prompt_embeds
    extra = cond_latent.to(fd.unet.dtype)
    caches, last = [], None
    for i, t in enumerate(sched.timesteps):
        x = sched.scale_model_input(lat, t)
        mode = plan[i]
        cache = None
        if mode == "S" and last is not None:
            cache = last
        elif mode == "X" and prev_caches is not None:
            # Nearest step of the previous frame that ran a full pass (ties: the later step), so a
            # cross-frame cache is always exactly one frame old.
            cand = [j for j, c in enumerate(prev_caches) if c is not None]
            if cand:
                j = min(cand, key=lambda j: (abs(j - i), -j))
                cache = warp_fn(prev_caches[j])
        if cache is None:
            cn_down, cn_mid = controlnet_forward(fd.controlnet, x, t, ehs, cond)
            eps, last = unet_forward(fd.unet, x, t, ehs, extra, cn_down, cn_mid)
            caches.append(last)
        else:
            cn_down, _ = controlnet_forward(fd.controlnet, x, t, ehs, cond, shallow=True)
            eps, _ = unet_forward(fd.unet, x, t, ehs, extra, cn_down, cache=cache)
            caches.append(None)
        lat = sched.step(eps.to(lat.dtype), t, lat, return_dict=False)[0]
    return lat, caches
