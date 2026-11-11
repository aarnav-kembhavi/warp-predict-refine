"""Image fidelity metrics on GPU tensors. PROVISIONAL (Track E takes these over).

Images are (1, 3, H, W) or (3, H, W) float in [0, 1]. Masked variants average the per pixel map over
a boolean [H, W] mask (for the valid / invalid split of PLAN.md Phase 3 task 4).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_LPIPS = {}


def lpips_model(net: str = "alex", device="cuda"):
    key = (net, str(device))
    if key not in _LPIPS:
        import lpips

        _LPIPS[key] = lpips.LPIPS(net=net, verbose=False, spatial=False).to(device).eval()
        _LPIPS[key + ("spatial",)] = lpips.LPIPS(net=net, verbose=False, spatial=True).to(device).eval()
    return _LPIPS[key]


def _b(x):
    return x[None] if x.dim() == 3 else x


@torch.no_grad()
def lpips_distance(a: torch.Tensor, b: torch.Tensor, net: str = "alex") -> float:
    """LPIPS (AlexNet by default, the variant recommended by its authors for use as a metric)."""
    m = lpips_model(net, a.device)
    return float(m(_b(a).float() * 2 - 1, _b(b).float() * 2 - 1).item())


@torch.no_grad()
def lpips_map(a: torch.Tensor, b: torch.Tensor, net: str = "alex") -> torch.Tensor:
    """Per pixel LPIPS map [H, W] (lpips spatial=True, upsampled to the input size)."""
    lpips_model(net, a.device)
    m = _LPIPS[(net, str(a.device), "spatial")]
    return m(_b(a).float() * 2 - 1, _b(b).float() * 2 - 1)[0, 0]


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> float:
    if mask is None:
        return float(x.mean())
    if not mask.any():
        return float("nan")
    return float(x[mask].mean())


@torch.no_grad()
def psnr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    se = ((_b(a).float() - _b(b).float()) ** 2)[0].mean(0)
    mse = masked_mean(se, mask)
    if mse != mse:  # nan: empty mask
        return float("nan")
    if mse == 0:
        return float("inf")
    return float(10.0 * torch.log10(torch.tensor(1.0 / mse)))


def _gauss(size=11, sigma=1.5, device="cpu"):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


@torch.no_grad()
def ssim_map(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """SSIM map [H, W] (Wang et al. 2004: Gaussian 11x11, sigma 1.5, K1 0.01, K2 0.03), mean over RGB."""
    x, y = _b(a).float(), _b(b).float()
    w = _gauss(device=x.device).expand(3, 1, 11, 11)
    pad = 5
    mu_x = F.conv2d(F.pad(x, [pad] * 4, mode="reflect"), w, groups=3)
    mu_y = F.conv2d(F.pad(y, [pad] * 4, mode="reflect"), w, groups=3)
    sxx = F.conv2d(F.pad(x * x, [pad] * 4, mode="reflect"), w, groups=3) - mu_x**2
    syy = F.conv2d(F.pad(y * y, [pad] * 4, mode="reflect"), w, groups=3) - mu_y**2
    sxy = F.conv2d(F.pad(x * y, [pad] * 4, mode="reflect"), w, groups=3) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return s[0].mean(0)


@torch.no_grad()
def ssim(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    return masked_mean(ssim_map(a, b), mask)


@torch.no_grad()
def fidelity(out: torch.Tensor, ref: torch.Tensor, valid: torch.Tensor | None = None) -> dict:
    """LPIPS / PSNR / SSIM against a reference, whole frame and split by a validity mask."""
    res = {
        "lpips": lpips_distance(out, ref),
        "psnr": psnr(out, ref),
        "ssim": ssim(out, ref),
    }
    if valid is not None:
        lm = lpips_map(out, ref)
        sm = ssim_map(out, ref)
        inv = ~valid
        res.update({
            "lpips_valid": masked_mean(lm, valid), "lpips_invalid": masked_mean(lm, inv),
            "psnr_valid": psnr(out, ref, valid), "psnr_invalid": psnr(out, ref, inv),
            "ssim_valid": masked_mean(sm, valid), "ssim_invalid": masked_mean(sm, inv),
            "frac_valid": float(valid.float().mean()),
        })
    return res
