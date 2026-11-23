"""Image-quality metrics. PSNR/SSIM are pure numpy/skimage; LPIPS is lazy (torch)."""
from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """a, b are float images in [0, 1]."""
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity for [0,1] RGB images."""
    return float(structural_similarity(a, b, channel_axis=-1, data_range=1.0))


def lpips_fn(device: str = "cuda"):
    """Return a callable (a,b)->float using LPIPS(AlexNet). Lazy: imports torch."""
    import lpips as _lpips
    import torch

    net = _lpips.LPIPS(net="alex").to(device).eval()

    def _score(a: np.ndarray, b: np.ndarray) -> float:
        def to_t(x):
            t = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
            return (t * 2 - 1).to(device)  # LPIPS expects [-1,1]
        with torch.no_grad():
            return float(net(to_t(a), to_t(b)).item())

    return _score


# --- Masked variants: score only pixels where `keep` is True (e.g. outside the arm mask).
# The GT frames contain the arm; a model that correctly leaves it out shouldn't be
# penalized for it.

def psnr_masked(a: np.ndarray, b: np.ndarray, keep: np.ndarray) -> float:
    """PSNR over kept pixels. a, b: [H, W, C] in [0, 1]; keep: [H, W] bool."""
    mse = float(np.mean((a[keep] - b[keep]) ** 2))
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def ssim_masked(a: np.ndarray, b: np.ndarray, keep: np.ndarray) -> float:
    """Mean of the per-pixel SSIM map over kept pixels."""
    _, smap = structural_similarity(a, b, channel_axis=-1, data_range=1.0, full=True)
    return float(smap[keep].mean())


def lpips_map_fn(device: str = "cuda"):
    """Return (a, b) -> [H, W] per-pixel LPIPS(AlexNet) map; mean over all pixels equals
    standard LPIPS, mean over kept pixels gives the masked score."""
    import lpips as _lpips
    import torch

    net = _lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval()

    def _map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        def to_t(x):
            return (torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float() * 2 - 1).to(device)
        with torch.no_grad():
            return net(to_t(a), to_t(b))[0, 0].cpu().numpy()

    return _map
