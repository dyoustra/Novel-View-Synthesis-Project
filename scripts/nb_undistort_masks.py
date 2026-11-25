"""Undistort arm masks exactly the way NerfBaselines undistorts images (run in the `nb` env).

NerfBaselines warps images with cameras.undistort_camera + warp_image_between_cameras;
reconstructing that map with OpenCV left a ~1 px residual shift (its crop/pixel-center
conventions differ), so we call its own functions. As a guard, the raw frames are warped
the same way and compared to the predictions' gt-color images.

Usage (nb env):
  python scripts/nb_undistort_masks.py --data outputs/wildgs@c4_global/dataset --pred /tmp/wgp \
      --masks masks --frames data/frames --out outputs/wildgs@c4_global/masks_undistorted
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from nerfbaselines import cameras
from nerfbaselines.datasets.colmap import load_colmap_dataset

MAX_GT_MISMATCH_LEVELS = 1.5


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="the dataset dir NerfBaselines trained on")
    p.add_argument("--pred", required=True, help="extracted predictions dir (gt-color/)")
    p.add_argument("--masks", default="masks")
    p.add_argument("--frames", default="data/frames")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ds = load_colmap_dataset(args.data, split="test")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    worst = 0.0
    for cam, path in zip(ds["cameras"], ds["image_paths"]):
        name = Path(path).name
        und = cameras.undistort_camera(cam)
        w, h = (int(v) for v in cam.image_sizes)
        raw = np.asarray(Image.open(Path(args.frames) / name).convert("RGB"))[:h, :w]
        mask = np.asarray(Image.open(Path(args.masks) / name).convert("L"))[:h, :w]
        warped_raw = cameras.warp_image_between_cameras(cam, und, raw)
        warped_mask = cameras.warp_image_between_cameras(cam, und, mask)
        gt = np.asarray(Image.open(Path(args.pred) / "gt-color" / name).convert("RGB"))
        if warped_raw.shape != gt.shape:
            raise SystemExit(f"{name}: warped {warped_raw.shape} vs gt {gt.shape}")
        mismatch = float(np.abs(warped_raw.astype(np.float64) - gt).mean())
        worst = max(worst, mismatch)
        if mismatch > MAX_GT_MISMATCH_LEVELS:
            raise SystemExit(f"{name}: warped frame differs from gt-color by {mismatch:.2f} levels")
        keep = np.squeeze(np.asarray(warped_mask)) > 127  # warp returns (H, W, 1) for 2-D input
        Image.fromarray(keep.astype(np.uint8) * 255).save(out / name)
    print(f"wrote {len(ds['cameras'])} undistorted masks -> {out} (worst GT mismatch {worst:.2f} levels)")


if __name__ == "__main__":
    main()
