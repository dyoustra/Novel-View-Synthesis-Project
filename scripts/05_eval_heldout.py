"""Stage 05: render held-out frames from a gsplat checkpoint and score them, masked + full.

Cameras, undistortion, crops, and masks come from the patched trainer's NVSDataset with
the same settings as training (normalized world space, undistorted OPENCV images), so the
evaluation sees exactly what training saw. Masked metrics score only pixels outside the
arm mask; full-image metrics are kept for comparison with the July numbers.

Writes <out>/metrics.json plus <out>/{render,gt,mask}/<name>.png for the grid script.

Usage:
  python scripts/05_eval_heldout.py --data sfm/c4/global --ckpt outputs/gs-arm@c4_global/ckpts/ckpt_29999_rank0.pt \
      --masks masks --heldout data/heldout.txt --out outputs/gs-arm@c4_global/eval
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nvs.metrics import lpips_map_fn, psnr, psnr_masked, ssim, ssim_masked
sys.path.insert(0, str(ROOT / "scripts"))
from gs_common import load_splats, load_trainer, render


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="SfM dir used for training (images/, sparse/0)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--masks", default="masks")
    p.add_argument("--heldout", default="data/heldout.txt")
    p.add_argument("--manifest", default="data/frames_manifest.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    tr = load_trainer()

    parser = tr.Parser(data_dir=args.data, factor=1, normalize=True, test_every=8)
    heldout = {ln.strip() for ln in open(args.heldout) if ln.strip()}
    valset = tr.NVSDataset(parser, split="val", heldout=heldout, loss_mask_dir=args.masks)
    with open(args.manifest) as f:
        episode_of = {f"frame_{int(r['frame']):05d}.png": int(r["episode"]) for r in csv.DictReader(f)}

    splats = load_splats(args.ckpt, args.device)
    lpips_map = lpips_map_fn(args.device)
    out = Path(args.out)
    for sub in ("render", "gt", "mask"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(len(valset)):
        data = valset[i]
        name = parser.image_names[valset.indices[i]]
        gt = data["image"].numpy() / 255.0
        keep = data["loss_mask"].numpy()
        h, w = gt.shape[:2]
        pred = render(splats, data["camtoworld"], data["K"], w, h, args.device)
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

    if not rows:
        raise SystemExit("No held-out frames are registered in this model.")
    keys = ["psnr_masked", "ssim_masked", "lpips_masked", "psnr", "ssim", "lpips"]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    (out / "metrics.json").write_text(json.dumps(
        {"data": args.data, "ckpt": args.ckpt, "n": len(rows), "mean": mean, "per_image": rows}, indent=2))
    print(f"{len(rows)} held-out frames  " + "  ".join(f"{k}={v:.3f}" for k, v in mean.items()))


if __name__ == "__main__":
    main()
