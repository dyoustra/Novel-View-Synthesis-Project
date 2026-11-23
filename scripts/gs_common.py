"""Shared gsplat helpers for the eval (05) and novel-view (06) scripts."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_trainer():
    """Import scripts/gsplat_trainer.py (Parser, NVSDataset) so eval/render see exactly the
    undistortion, crops, normalization, and masks that training used."""
    spec = importlib.util.spec_from_file_location("gsplat_trainer", ROOT / "scripts/gsplat_trainer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_splats(ckpt_path: str, device: str) -> dict:
    s = torch.load(ckpt_path, map_location=device, weights_only=True)["splats"]
    colors = torch.cat([s["sh0"], s["shN"]], dim=1)
    return dict(
        means=s["means"], quats=s["quats"], scales=torch.exp(s["scales"]),
        opacities=torch.sigmoid(s["opacities"]), colors=colors,
        sh_degree=int(np.sqrt(colors.shape[1]) - 1),
    )


@torch.no_grad()
def render(splats: dict, c2w, K, width: int, height: int, device: str) -> np.ndarray:
    """Render one camera (c2w 4x4 and K 3x3, numpy or torch) -> [H, W, 3] float in [0, 1].
    Same settings as the trainer's defaults (packed=False, classic rasterization)."""
    from gsplat.rendering import rasterization

    c2w = torch.as_tensor(np.asarray(c2w), dtype=torch.float32, device=device)
    K = torch.as_tensor(np.asarray(K), dtype=torch.float32, device=device)
    out, _, _ = rasterization(
        splats["means"], splats["quats"], splats["scales"], splats["opacities"], splats["colors"],
        torch.linalg.inv(c2w)[None], K[None], width=width, height=height,
        sh_degree=splats["sh_degree"], packed=False, rasterize_mode="classic",
    )
    return out[0].clamp(0, 1).cpu().numpy()
