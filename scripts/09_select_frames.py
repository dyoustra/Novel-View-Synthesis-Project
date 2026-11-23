"""Phase 4: write the shared held-out list and the 25 novel-view reference frames.

Candidates = frames registered by EVERY given SfM model, so all compared runs can be
evaluated on the same held-out frames. Held-out: ~1 in 8 per episode. References: 25
non-held-out frames, >= 2 per episode.

Usage:
  python scripts/09_select_frames.py --models sfm/c4/incremental sfm/c4/global sfm/c4/global_vgc
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nvs.colmap_io import parse_images_txt
from nvs.selection import select_heldout, select_refs


def frame_number(name: str) -> int:
    return int(name.split("_")[1].split(".")[0])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="SfM dirs containing sparse/0")
    p.add_argument("--manifest", default="data/frames_manifest.csv")
    p.add_argument("--heldout-out", default="data/heldout.txt")
    p.add_argument("--refs-out", default="data/refs.txt")
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--n-refs", type=int, default=25)
    args = p.parse_args()

    with open(args.manifest) as f:
        episode_of = {int(r["frame"]): int(r["episode"]) for r in csv.DictReader(f)}

    registered = None
    for m in args.models:
        names = {pp.name for pp in parse_images_txt(Path(m) / "sparse/0/images.txt")}
        frames = {frame_number(n) for n in names}
        print(f"{m}: {len(frames)} registered")
        registered = frames if registered is None else registered & frames
    candidates = sorted(registered)

    held = select_heldout(candidates, episode_of, every=args.every)
    refs = select_refs([f for f in candidates if f not in set(held)], episode_of,
                       n_refs=args.n_refs)

    for path, frames in [(args.heldout_out, held), (args.refs_out, refs)]:
        Path(path).write_text("".join(f"frame_{f:05d}.png\n" for f in frames))
        per_ep = {}
        for f in frames:
            per_ep[episode_of[f]] = per_ep.get(episode_of[f], 0) + 1
        print(f"{path}: {len(frames)} frames; per episode {dict(sorted(per_ep.items()))}")


if __name__ == "__main__":
    main()
