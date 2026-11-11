"""Image fidelity metrics on GPU tensors. Images are (1, 3, H, W) float in [0, 1]."""

from __future__ import annotations

import torch

_LPIPS = {}


def lpips_model(net: str = "alex", device="cuda"):
    key = (net, str(device))
    if key not in _LPIPS:
        import lpips

        _LPIPS[key] = lpips.LPIPS(net=net, verbose=False).to(device).eval()
    return _LPIPS[key]


@torch.no_grad()
def lpips_distance(a: torch.Tensor, b: torch.Tensor, net: str = "alex") -> float:
    """LPIPS (AlexNet by default, the variant recommended by its authors for use as a metric)."""
    m = lpips_model(net, a.device)
    return float(m(a.float() * 2 - 1, b.float() * 2 - 1).item())


@torch.no_grad()
def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = torch.mean((a.float() - b.float()) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * torch.log10(1.0 / mse))
