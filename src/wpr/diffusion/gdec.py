"""G-buffer guided tiny latent decoder ("gdec"). EXPLORATORY.

Motivation (runs of 2026-11-16): with 3 to 4 denoising steps the SD VAE (encode + decode) is about half
of the frame time, and the tiny autoencoder TAESD costs about 0.08 LPIPS against the baseline. The
renderer already has full resolution geometry and albedo, which is exactly the high frequency
information a 64x64 latent cannot carry. So: start from the TAESD decoder and inject features of the
full resolution G-buffer (9 channels: base colour, normals, depth, roughness, metallic, as fed to
FrameDiffuser) at 1/4, 1/2 and full resolution. Optionally the previous output warped into the current
view plus its validity mask is a further input (temporal variant, 4 more channels).

The injections are zero initialised, so the untrained model is exactly TAESD.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, 1, 1),
                         nn.ReLU(inplace=True))


class GuidedDecoder(nn.Module):
    def __init__(self, taesd_decoder_layers: nn.Sequential, g_channels: int = 9, temporal: bool = False, width: int = 32):
        super().__init__()
        self.layers = taesd_decoder_layers
        self.temporal = temporal
        cin = g_channels + (4 if temporal else 0)
        # indices of the layers after which the feature map is at 1/4, 1/2 and full resolution
        ups = [i for i, m in enumerate(self.layers) if isinstance(m, nn.Upsample)]
        assert len(ups) == 3, "unexpected TAESD decoder layout"
        self.inject_at = {ups[0] + 1: 2, ups[1] + 1: 1, ups[2] + 1: 0}  # after the conv that follows each upsample
        self.g_full = _block(cin, width)
        self.g_half = _block(width, width * 2, 2)
        self.g_quarter = _block(width * 2, width * 2, 2)
        self.proj = nn.ModuleList([nn.Conv2d(width, 64, 1), nn.Conv2d(width * 2, 64, 1), nn.Conv2d(width * 2, 64, 1)])
        for p in self.proj:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def forward(self, latent, gbuffer, warped_prev=None, valid=None):
        """latent (B, 4, h, w) scaled SD latent; gbuffer (B, 9, 8h, 8w) in [-1, 1];
        warped_prev (B, 3, 8h, 8w) in [0, 1] and valid (B, 1, 8h, 8w) for the temporal variant.
        Returns the image in [0, 1] (not clamped)."""
        g = gbuffer
        if self.temporal:
            g = torch.cat([g, warped_prev * 2 - 1, valid], dim=1)
        f0 = self.g_full(g)
        f1 = self.g_half(f0)
        f2 = self.g_quarter(f1)
        feats = [f0, f1, f2]
        x = torch.tanh(latent / 3) * 3  # as in diffusers' DecoderTiny
        for i, m in enumerate(self.layers):
            x = m(x)
            if i in self.inject_at:
                k = self.inject_at[i]
                x = x + self.proj[k](feats[k])
        return x  # the TAESD layers already output [0, 1]


def build(temporal: bool = False, device="cuda", dtype=torch.float32) -> GuidedDecoder:
    from diffusers import AutoencoderTiny

    t = AutoencoderTiny.from_pretrained("madebyollin/taesd")
    return GuidedDecoder(t.decoder.layers, temporal=temporal).to(device, dtype)


def load(path, device="cuda", dtype=torch.float16) -> GuidedDecoder:
    ck = torch.load(path, map_location="cpu")
    m = build(temporal=ck["temporal"], device="cpu", dtype=torch.float32)
    m.load_state_dict(ck["state_dict"])
    m.gscale = float(ck.get("gscale", 1.0))  # 0 = trained with the G-buffer zeroed (control): feed zeros
    return m.to(device, dtype).eval()
