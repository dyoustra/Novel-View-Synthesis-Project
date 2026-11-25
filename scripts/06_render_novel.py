"""Stage 06: 4 novel views per reference frame — small and large nudges from the real
camera, re-aimed at the scene content it was looking at (matching the example outputs).

Per reference: look-at point = median depth of the sparse points that camera observed,
along its optical axis. Offsets are (right, down, forward) fractions of the camera-to-look-at
distance along the reference camera's own axes. Presets:
  deliverable  ±0.08 sideways, 0.15 sideways, and a forward dolly (0.15) with a slight
               sideways move. The robot's camera only pushes straight in, so forward along
               its path is the best-observed direction; ±0.30 sideways broke down, and a
               dolly *back* exposed near-camera floaters.
  sweep        0.05 / 0.10 / 0.15 / 0.20 to the right: quality vs. distance (report figure). Everything happens in gsplat's normalized frame (same Parser settings as training);
poses are also exported in COLMAP's world frame for other renderers (e.g. wild-gaussians).

Writes <out>/ref<frame>_orig.png (undistorted reference), ref<frame>_view<k>.png,
poses.json, and sheet_XX.png contact sheets (reference | 4 views, one row per reference).

Usage:
  python scripts/06_render_novel.py --data sfm/c4/global --ckpt outputs/gs-arm@c4_global/ckpts/ckpt_29999_rank0.pt \
      --out outputs/gs-arm@c4_global/novel
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from gs_common import load_splats, load_trainer, render
from nvs.trajectory import look_at_point, nudge_poses


# (right, down, forward) as fractions of the look-at distance; -down = up, -forward = back.
PRESETS = {
    "deliverable": [(0.08, 0.0, 0.0), (-0.08, 0.0, 0.0), (0.15, 0.0, 0.0), (0.05, 0.0, 0.15)],
    "sweep": [(0.05, 0.0, 0.0), (0.10, 0.0, 0.0), (0.15, 0.0, 0.0), (0.20, 0.0, 0.0)],
}


def to_colmap_world(c2w_norm: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Undo gsplat's world normalization (a similarity: rotation, translation, scale)."""
    c2w = np.linalg.inv(transform) @ c2w_norm
    c2w[:3, :3] /= np.linalg.norm(c2w[:3, :3], axis=0)  # strip the scale from the rotation
    return c2w


def save(path: Path, img: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor((img * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--refs", default="data/refs.txt")
    p.add_argument("--out", required=True)
    p.add_argument("--preset", choices=sorted(PRESETS), default="deliverable")
    p.add_argument("--offsets", help='custom "right,down,forward;..." (overrides --preset)')
    p.add_argument("--device", default="cuda")
    p.add_argument("--refs-per-sheet", type=int, default=5)
    args = p.parse_args()

    offsets = (PRESETS[args.preset] if not args.offsets else
               [tuple(float(v) for v in o.split(",")) for o in args.offsets.split(";")])

    tr = load_trainer()
    parser = tr.Parser(data_dir=args.data, factor=1, normalize=True, test_every=8)
    refs = [ln.strip() for ln in open(args.refs) if ln.strip()]
    missing = [r for r in refs if r not in parser.image_names]
    if missing:
        print(f"skipping {len(missing)} refs not registered in this model: {missing}")
    refs = [r for r in refs if r in parser.image_names]
    # The "val" split of a dataset whose held-out list is the refs = exactly the refs,
    # undistorted and cropped the same way as training images.
    ds = tr.NVSDataset(parser, split="val", heldout=set(refs))
    splats = load_splats(args.ckpt, args.device)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    poses_out, rows = {}, []
    for i in range(len(ds)):
        data = ds[i]
        name = parser.image_names[ds.indices[i]]
        stem = "ref" + name.split("_")[1].split(".")[0]
        c2w = data["camtoworld"].numpy().astype(np.float64)
        K = data["K"].numpy()
        orig = data["image"].numpy() / 255.0
        h, w = orig.shape[:2]
        pts = parser.points[parser.point_indices[name]]
        target = look_at_point(c2w, pts)
        depths = (pts - c2w[:3, 3]) @ c2w[:3, 2]
        views = nudge_poses(c2w, target, offsets)

        save(out / f"{stem}_orig.png", orig)
        imgs = [orig]
        for k, v in enumerate(views):
            img = render(splats, v, K, w, h, args.device)
            save(out / f"{stem}_view{k}.png", img)
            imgs.append(img)
        rows.append((stem, imgs))
        poses_out[name] = {
            # For single-image methods (ZeroNVS, stage 07): reference camera, FOV, and the
            # 20th-percentile depth of its sparse points — ZeroNVS's scene-scale definition,
            # here from real SfM depth instead of monocular depth estimation.
            "ref_c2w_normalized": c2w.tolist(),
            "fov_x_deg": float(np.degrees(2 * np.arctan(w / (2 * K[0, 0])))),
            "fov_y_deg": float(np.degrees(2 * np.arctan(h / (2 * K[1, 1])))),
            "depth_q20": float(np.quantile(depths[depths > 0], 0.2)),
            "look_at_distance": float(np.linalg.norm(target - c2w[:3, 3])),
            "offsets_right_down_forward": offsets,
            "c2w_normalized": [v.tolist() for v in views],
            "c2w_colmap_world": [to_colmap_world(v, parser.transform).tolist() for v in views],
        }

    (out / "poses.json").write_text(json.dumps(poses_out, indent=1))

    tile = 200
    labels = ["reference"] + [f"view{k} (" + ", ".join(f"{v:+.2f}" for v in o) + ")"
                              for k, o in enumerate(offsets)]
    for s in range(0, len(rows), args.refs_per_sheet):
        sheet_rows = []
        for stem, imgs in rows[s : s + args.refs_per_sheet]:
            tiles = []
            for j, img in enumerate(imgs):
                t = cv2.resize((img * 255).astype(np.uint8), (tile, tile), interpolation=cv2.INTER_AREA)
                t = cv2.cvtColor(t, cv2.COLOR_RGB2BGR)
                bar = np.zeros((18, tile, 3), np.uint8)
                cv2.putText(bar, f"{stem} {labels[j]}" if j == 0 else labels[j], (3, 13),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(np.vstack([bar, t]))
            sheet_rows.append(np.hstack(tiles))
        cv2.imwrite(str(out / f"sheet_{s // args.refs_per_sheet:02d}.png"), np.vstack(sheet_rows))
    print(f"Rendered {len(rows)} refs x {len(offsets)} views -> {out}")


if __name__ == "__main__":
    main()
