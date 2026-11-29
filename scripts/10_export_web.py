"""Stage 10: export the final 3DGS model + cameras + photos for the web viewer (web/).

Writes <out>/:
  scene.ply             gsplat export_splats (raw 3DGS PLY, ~150 MB; convert to .sog on the
                        machine with Node: see web/README.md — never deploy the .ply)
  cameras.json          250 recorded cameras + novel-view poses, in the viewer frame (floor
                        level, up = +Y) with three.js camera axes; plus the alignment matrix
                        that maps the splat's (normalized) frame into the viewer frame
  frames/<name>.jpg     undistorted frames (same crop as training), for the photo overlay
  zeronvs/<ref>_view<k>.jpg  ZeroNVS samples for the novel-view poses (if available)

Run from the `nvs` env:
  python scripts/10_export_web.py --data sfm/c4/global \
      --ckpt "outputs/gs-arm@c4_global/ckpts/ckpt_29999_rank0.pt" \
      --novel "outputs/gs-arm@c4_global/novel" --zeronvs outputs/zeronvs --out outputs/web_export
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
sys.path.insert(0, str(ROOT / "scripts"))
from gs_common import load_trainer
from nvs.web_export import alignment_matrix, to_three_camera

JPEG_QUALITY = 82


def rows(m: np.ndarray) -> list:
    return np.round(np.asarray(m, dtype=np.float64), 6).tolist()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--novel", required=True, help="stage 06 output dir with poses.json")
    p.add_argument("--zeronvs", help="stage 07 output dir (optional)")
    p.add_argument("--heldout", default="data/heldout.txt")
    p.add_argument("--manifest", default="data/frames_manifest.csv")
    p.add_argument("--out", default="outputs/web_export")
    args = p.parse_args()

    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    tr = load_trainer()
    from gsplat import export_splats

    parser = tr.Parser(data_dir=args.data, factor=1, normalize=True, test_every=8)
    names = list(parser.image_names)

    s = torch.load(args.ckpt, map_location="cpu", weights_only=True)["splats"]
    export_splats(means=s["means"], scales=s["scales"], quats=s["quats"],
                  opacities=s["opacities"], sh0=s["sh0"], shN=s["shN"],
                  format="ply", save_to=str(out / "scene.ply"))
    print(f"scene.ply: {s['means'].shape[0]} gaussians, {(out / 'scene.ply').stat().st_size / 1e6:.0f} MB")

    heldout = {ln.strip() for ln in open(args.heldout) if ln.strip()}
    novel = json.loads((Path(args.novel) / "poses.json").read_text())
    with open(args.manifest) as f:
        manifest = {f"frame_{int(r['frame']):05d}.png": r for r in csv.DictReader(f)}

    # All frames through the training dataset class: identical undistortion, crop, and K.
    ds = tr.NVSDataset(parser, split="val", heldout=set(names))
    c2ws = np.stack([parser.camtoworlds[names.index(parser.image_names[i])] for i in ds.indices])
    align = alignment_matrix(np.asarray(parser.camtoworlds, dtype=np.float64))

    cameras = []
    for i in range(len(ds)):
        data = ds[i]
        name = parser.image_names[ds.indices[i]]
        img = data["image"].numpy().astype(np.uint8)
        h, w = img.shape[:2]
        K = data["K"].numpy()
        jpg = name.replace(".png", ".jpg")
        cv2.imwrite(str(out / "frames" / jpg), cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        m = manifest[name]
        cam = {
            "name": name, "frame": int(m["frame"]), "episode": int(m["episode"]),
            "time_s": float(m["time_s"]),
            "role": "ref" if name in novel else ("heldout" if name in heldout else "train"),
            "image": f"frames/{jpg}", "width": w, "height": h,
            "fov_y_deg": float(np.degrees(2 * np.arctan(h / (2 * K[1, 1])))),
            "c2w": rows(to_three_camera(data["camtoworld"].numpy().astype(np.float64), align)),
        }
        if name in novel:
            info = novel[name]
            stem = "ref" + name.split("_")[1].split(".")[0]
            cam["look_at_distance"] = info["look_at_distance"]
            cam["novel"] = []
            for k, (c2w_n, off) in enumerate(zip(info["c2w_normalized"], info["offsets_right_down_forward"])):
                view = {"offset": off, "c2w": rows(to_three_camera(np.asarray(c2w_n), align))}
                zsrc = Path(args.zeronvs) / f"{stem}_view{k}.png" if args.zeronvs else None
                if zsrc is not None and zsrc.exists():
                    (out / "zeronvs").mkdir(exist_ok=True)
                    zimg = cv2.imread(str(zsrc))
                    cv2.imwrite(str(out / "zeronvs" / f"{stem}_view{k}.jpg"), zimg,
                                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    view["zeronvs"] = f"zeronvs/{stem}_view{k}.jpg"
                cam["novel"].append(view)
        cameras.append(cam)

    ref_dists = [c["look_at_distance"] for c in cameras if "look_at_distance" in c]
    meta = {
        "splat": "scene.sog",
        "align": rows(align),  # row-major: normalized (splat) frame -> viewer frame
        "median_look_at_distance": float(np.median(ref_dists)),
        "n_gaussians": int(s["means"].shape[0]),
        "episodes": sorted({c["episode"] for c in cameras}),
        "cameras": cameras,
    }
    (out / "cameras.json").write_text(json.dumps(meta))
    roles = {r: sum(c["role"] == r for c in cameras) for r in ("train", "heldout", "ref")}
    print(f"cameras.json: {len(cameras)} cameras {roles}; median look-at distance "
          f"{meta['median_look_at_distance']:.3f}")


if __name__ == "__main__":
    main()
