"""Stage 04 (Method B): train wild-gaussians on the SfM dataset (no masks — the arm is
left for wild-gaussians' transient/uncertainty modeling to handle).

wild-gaussians needs CUDA 11.8 / Py3.11 — incompatible with the gsplat (nvs) CUDA-13 env.
It ships as a NerfBaselines method, so run this from the dedicated `nb` env; --backend
conda makes NerfBaselines build and manage the isolated CUDA-11.8 method env itself
(slow the first time).

Split: NerfBaselines' COLMAP loader reads train_list.txt / test_list.txt from the dataset
dir. We build <out>/dataset as symlinks (images/, sparse/) plus those lists generated from
--heldout, so wild-gaussians holds out exactly the same frames as the gsplat runs.

Usage (from the `nb` env):
  python scripts/04_train_wildgs.py --data sfm/c4/global --heldout data/heldout.txt \
      --out outputs/wildgs@c4_global --device 0
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def build_dataset(data: Path, heldout: Path, dst: Path) -> tuple[int, int]:
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("images", "sparse"):
        link = dst / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to((data / name).resolve())
    held = {ln.strip() for ln in heldout.read_text().splitlines() if ln.strip()}
    names = sorted(p.name for p in (data / "images").iterdir() if p.suffix == ".png")
    train = [n for n in names if n not in held]
    test = [n for n in names if n in held]
    (dst / "train_list.txt").write_text("\n".join(train) + "\n")
    (dst / "test_list.txt").write_text("\n".join(test) + "\n")
    return len(train), len(test)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="sfm/c4/global", help="SfM dir with images/ and sparse/0")
    p.add_argument("--heldout", default="data/heldout.txt")
    p.add_argument("--out", default="outputs/wildgs@c4_global")
    p.add_argument("--device", default="0")
    args = p.parse_args()

    out = Path(args.out)
    n_train, n_test = build_dataset(Path(args.data), Path(args.heldout), out / "dataset")
    print(f"dataset: {n_train} train / {n_test} test images -> {out / 'dataset'}")
    # Images the SfM model didn't register are ignored by the loader; the lists only
    # need to name a superset.
    cmd = [
        "nerfbaselines", "train",
        "--method", "wild-gaussians",
        "--data", str(out / "dataset"),
        "--output", str(out / "train"),
        "--backend", "conda",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.device}
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
    print(f"wild-gaussians training complete -> {out / 'train'}")


if __name__ == "__main__":
    main()
