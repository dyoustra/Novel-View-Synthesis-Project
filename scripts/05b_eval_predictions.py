"""Stage 05b: masked held-out metrics for NerfBaselines predictions (e.g. wild-gaussians).

NerfBaselines undistorts and crops images its own way (here 478x477, vs gsplat's 479x479),
so the arm masks must be undistorted by NerfBaselines itself: run nb_undistort_masks.py in
the `nb` env first (it also verifies the warp reproduces NerfBaselines' GT), then this.

Writes the same layout as 05_eval_heldout.py (<out>/metrics.json, render/ gt/ mask/), so
08_make_grids.py can include the run.

Usage:
  tar xzf outputs/wildgs@c4_global/train/predictions-70000.tar.gz -C /tmp/wgp
  (nb env)  python scripts/nb_undistort_masks.py --data outputs/wildgs@c4_global/dataset --pred /tmp/wgp \
                --out outputs/wildgs@c4_global/masks_undistorted
  (nvs env) python scripts/05b_eval_predictions.py --pred /tmp/wgp \
                --masks outputs/wildgs@c4_global/masks_undistorted --out outputs/wildgs@c4_global/eval
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nvs.metrics import lpips_map_fn, psnr, psnr_masked, ssim, ssim_masked

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="extracted predictions dir (color/, gt-color/, cameras/)")
    p.add_argument("--masks", required=True, help="undistorted masks from nb_undistort_masks.py")
    p.add_argument("--manifest", default="data/frames_manifest.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    with open(args.manifest) as f:
        episode_of = {f"frame_{int(r['frame']):05d}.png": int(r["episode"]) for r in csv.DictReader(f)}
    lpips_map = lpips_map_fn(args.device)
    pred_dir, out = Path(args.pred), Path(args.out)
    for sub in ("render", "gt", "mask"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for cam_file in sorted((pred_dir / "cameras").glob("*.npz")):
        name = cam_file.stem + ".png"
        pred = cv2.cvtColor(cv2.imread(str(pred_dir / "color" / name)), cv2.COLOR_BGR2RGB) / 255.0
        gt = cv2.cvtColor(cv2.imread(str(pred_dir / "gt-color" / name)), cv2.COLOR_BGR2RGB) / 255.0
        keep = cv2.imread(str(Path(args.masks) / name), cv2.IMREAD_GRAYSCALE) > 127
        assert keep.shape == gt.shape[:2], (name, keep.shape, gt.shape)

        lmap = lpips_map(gt, pred)
        rows.append({
            "name": name, "episode": episode_of[name], "keep_frac": float(keep.mean()),
            "psnr_masked": psnr_masked(gt, pred, keep), "ssim_masked": ssim_masked(gt, pred, keep),
            "lpips_masked": float(lmap[keep].mean()),
            "psnr": psnr(gt, pred), "ssim": ssim(gt, pred), "lpips": float(lmap.mean()),
        })
        for sub, img in (("render", pred), ("gt", gt)):
            cv2.imwrite(str(out / sub / name), cv2.cvtColor((img * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / "mask" / name), keep.astype(np.uint8) * 255)

    keys = ["psnr_masked", "ssim_masked", "lpips_masked", "psnr", "ssim", "lpips"]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    (out / "metrics.json").write_text(json.dumps(
        {"pred": args.pred, "n": len(rows), "mean": mean, "per_image": rows}, indent=2))
    print(f"{len(rows)} frames  "
          + "  ".join(f"{k}={v:.3f}" for k, v in mean.items()))


if __name__ == "__main__":
    main()
