"""Phase 5: held-out comparison sheets + metrics table across training runs.

Reads <run>/eval/{metrics.json, render/, gt/, mask/} written by 05_eval_heldout.py.
Sheets: one row per held-out frame — GT with the arm-mask outline, then each run's render,
masked PSNR under each tile. Runs that didn't register a frame show a blank tile.
Table: means over all frames each run has, and over the frames common to ALL runs (the
fair comparison when one run, e.g. the June baseline, covers fewer frames).

Usage:
  python scripts/08_make_grids.py --runs outputs/gs-arm@baseline outputs/gs-arm@c4_incremental ... \
      --out outputs/comparisons
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

TILE = 240
KEYS = ["psnr_masked", "ssim_masked", "lpips_masked", "psnr", "ssim", "lpips"]


def label(img: np.ndarray, text: str, top: bool = False) -> np.ndarray:
    h = 22
    bar = np.zeros((h, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img] if top else [img, bar])


def tile(path: Path, mask_path: Path | None = None) -> np.ndarray:
    if not path.exists():
        return np.full((TILE, TILE, 3), 40, np.uint8)
    img = cv2.resize(cv2.imread(str(path)), (TILE, TILE), interpolation=cv2.INTER_AREA)
    if mask_path is not None and mask_path.exists():
        keep = cv2.resize(cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE), (TILE, TILE),
                          interpolation=cv2.INTER_NEAREST) > 127
        contours, _ = cv2.findContours((~keep).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (255, 255, 0), 1)
    return img


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default="outputs/comparisons")
    p.add_argument("--rows-per-sheet", type=int, default=6)
    p.add_argument("--labels", nargs="+", help="column titles, one per run (default: run dir names)")
    args = p.parse_args()

    runs = [Path(r) for r in args.runs]
    labels = args.labels or [r.name.replace("gs-arm@", "") for r in runs]
    assert len(labels) == len(runs), "need one --labels entry per run"
    metrics = {r: json.loads((r / "eval/metrics.json").read_text()) for r in runs}
    per = {r: {row["name"]: row for row in metrics[r]["per_image"]} for r in runs}
    names = sorted(set().union(*per.values()))
    common = sorted(set.intersection(*(set(v) for v in per.values())))
    gt_run = max(runs, key=lambda r: len(per[r]))  # GT tiles from the run covering most frames

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with (out / "heldout_table.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "subset", "n"] + KEYS)
        for subset, sel in (("own", None), (f"common_{len(common)}", common)):
            for r in runs:
                rows = [per[r][n] for n in (sel if sel is not None else per[r])]
                w.writerow([r.name, subset, len(rows)] + [f"{np.mean([x[k] for x in rows]):.4f}" for k in KEYS])
    print((out / "heldout_table.csv").read_text())

    header = [label(np.zeros((0, TILE, 3), np.uint8), "real frame (arm outlined)", top=True)]
    header += [label(np.zeros((0, TILE, 3), np.uint8), lab, top=True) for lab in labels]
    for s in range(0, len(names), args.rows_per_sheet):
        rows = []
        for n in names[s : s + args.rows_per_sheet]:
            cells = [label(tile(gt_run / "eval/gt" / n, gt_run / "eval/mask" / n), n.replace(".png", ""))]
            for r in runs:
                txt = f"{per[r][n]['psnr_masked']:.1f} dB (masked)" if n in per[r] else "not registered"
                cells.append(label(tile(r / "eval/render" / n), txt))
            rows.append(np.hstack(cells))
        sheet = np.vstack([np.hstack(header)] + rows)
        path = out / f"heldout_{s // args.rows_per_sheet:02d}.png"
        cv2.imwrite(str(path), sheet)
    print(f"Wrote {len(range(0, len(names), args.rows_per_sheet))} sheets to {out}")


if __name__ == "__main__":
    main()
