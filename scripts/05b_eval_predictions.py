"""Stage 05b: masked held-out metrics for NerfBaselines predictions (e.g. wild-gaussians).

NerfBaselines undistorts and crops images its own way (here 478x477, vs gsplat's 479x479),
so the arm masks are rebuilt for *its* cameras: the undistortion map comes from the
original COLMAP camera (with distortion) and each prediction's undistorted pinhole camera
(cameras/<name>.npz). The same map applied to the raw frame must reproduce NerfBaselines'
gt-color image — checked per frame, so a wrong map fails loudly instead of skewing scores.

Writes the same layout as 05_eval_heldout.py (<out>/metrics.json, render/ gt/ mask/), so
08_make_grids.py can include the run.

Usage:
  tar xzf outputs/wildgs@c4_global/train/predictions-70000.tar.gz -C /tmp/wgp
  python scripts/05b_eval_predictions.py --pred /tmp/wgp --colmap-model sfm/c4/global/sparse/0 \
      --out outputs/wildgs@c4_global/eval
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nvs.metrics import lpips_map_fn, psnr, psnr_masked, ssim, ssim_masked

# A correct map reproduces NerfBaselines' GT up to interpolation differences (~1 level).
MAX_GT_MISMATCH = 3.0 / 255


def opencv_camera(model_dir: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """K, distortion (k1,k2,p1,p2), and (w,h) of the single OPENCV camera in a COLMAP model."""
    cams = model_dir / "cameras.txt"
    tmp = None
    if not cams.exists():
        tmp = tempfile.mkdtemp()
        subprocess.run(["colmap", "model_converter", "--input_path", str(model_dir),
                        "--output_path", tmp, "--output_type", "TXT"], check=True,
                       capture_output=True, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
        cams = Path(tmp) / "cameras.txt"
    line = [ln for ln in cams.read_text().splitlines() if ln.strip() and not ln.startswith("#")][0].split()
    assert line[1] == "OPENCV", line[1]
    w, h = int(line[2]), int(line[3])
    fx, fy, cx, cy, k1, k2, p1, p2 = map(float, line[4:12])
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    return K, np.array([k1, k2, p1, p2]), (w, h)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="extracted predictions dir (color/, gt-color/, cameras/)")
    p.add_argument("--colmap-model", required=True, help="COLMAP model dir the method trained on")
    p.add_argument("--frames", default="data/frames")
    p.add_argument("--masks", default="masks")
    p.add_argument("--manifest", default="data/frames_manifest.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    K0, dist, _ = opencv_camera(Path(args.colmap_model))
    with open(args.manifest) as f:
        episode_of = {f"frame_{int(r['frame']):05d}.png": int(r["episode"]) for r in csv.DictReader(f)}
    lpips_map = lpips_map_fn(args.device)
    pred_dir, out = Path(args.pred), Path(args.out)
    for sub in ("render", "gt", "mask"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for cam_file in sorted((pred_dir / "cameras").glob("*.npz")):
        name = cam_file.stem + ".png"
        cam = np.load(cam_file)
        fx, fy, cx, cy = cam["intrinsics"]
        w, h = (int(v) for v in cam["image_sizes"])
        K1 = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        mapx, mapy = cv2.initUndistortRectifyMap(K0, dist, None, K1, (w, h), cv2.CV_32FC1)

        pred = cv2.cvtColor(cv2.imread(str(pred_dir / "color" / name)), cv2.COLOR_BGR2RGB) / 255.0
        gt = cv2.cvtColor(cv2.imread(str(pred_dir / "gt-color" / name)), cv2.COLOR_BGR2RGB) / 255.0
        raw = cv2.cvtColor(cv2.imread(str(Path(args.frames) / name)), cv2.COLOR_BGR2RGB) / 255.0
        rebuilt = cv2.remap(raw, mapx, mapy, cv2.INTER_LINEAR)
        mismatch = float(np.abs(rebuilt - gt)[5:-5, 5:-5].mean())  # ignore the border
        if mismatch > MAX_GT_MISMATCH:
            raise SystemExit(f"{name}: undistortion map doesn't reproduce NerfBaselines' GT "
                             f"(mean abs diff {mismatch * 255:.1f} levels); masks would be misaligned.")
        mask_raw = cv2.imread(str(Path(args.masks) / name), cv2.IMREAD_GRAYSCALE)
        keep = cv2.remap(mask_raw, mapx, mapy, cv2.INTER_NEAREST) > 127

        lmap = lpips_map(gt, pred)
        rows.append({
            "name": name, "episode": episode_of[name], "keep_frac": float(keep.mean()),
            "gt_rebuild_mismatch_levels": mismatch * 255,
            "psnr_masked": psnr_masked(gt, pred, keep), "ssim_masked": ssim_masked(gt, pred, keep),
            "lpips_masked": float(lmap[keep].mean()),
            "psnr": psnr(gt, pred), "ssim": ssim(gt, pred), "lpips": float(lmap.mean()),
        })
        for sub, img in (("render", pred), ("gt", gt)):
            cv2.imwrite(str(out / sub / name), cv2.cvtColor((img * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / "mask" / name), keep.astype(np.uint8) * 255)

    keys = ["psnr_masked", "ssim_masked", "lpips_masked", "psnr", "ssim", "lpips"]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    worst = max(r["gt_rebuild_mismatch_levels"] for r in rows)
    (out / "metrics.json").write_text(json.dumps(
        {"pred": args.pred, "n": len(rows), "mean": mean, "per_image": rows}, indent=2))
    print(f"{len(rows)} frames (GT rebuild mismatch <= {worst:.2f} levels)  "
          + "  ".join(f"{k}={v:.3f}" for k, v in mean.items()))


if __name__ == "__main__":
    main()
