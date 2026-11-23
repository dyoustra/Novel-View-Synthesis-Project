"""Stage 01b: map each extracted frame back to its source video frame, timestamp, and episode.

Stage 01 didn't record which video frame each PNG came from. Its selection is
deterministic, so we re-run it (same --stride/--target/--min-score) without rewriting
any frames, and verify the recovered frames match the existing PNGs. Episodes come from
ffmpeg scene-cut detection, since the input video is a montage of robot episodes.

Usage:
  python scripts/01b_frame_manifest.py --video input/nvs_example_input_video.mp4 \
      --frames data/frames --out data/frames_manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nvs.episodes import assign_episodes, parse_scene_cuts
from nvs.sharpness import laplacian_variance, select_sharp_frames

# Decoders on different machines can differ by a few intensity levels; a wrong frame
# match differs by far more than this.
MAX_MEAN_ABS_DIFF = 2.0


def detect_cuts(video: str, threshold: float) -> list[float]:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", video,
         "-vf", f"select='gt(scene,{threshold})',showinfo", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    return parse_scene_cuts(proc.stderr)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--frames", default="data/frames")
    p.add_argument("--out", default="data/frames_manifest.csv")
    p.add_argument("--target", type=int, default=250)
    p.add_argument("--min-score", type=float, default=50.0)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--scene-threshold", type=float, default=0.3)
    p.add_argument("--cuts", type=float, nargs="*",
                   help="cut timestamps in seconds; overrides ffmpeg detection")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Pass 1: score exactly the frames stage 01 scored.
    sampled_src, scores = [], []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.stride == 0:
            sampled_src.append(idx)
            scores.append(laplacian_variance(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        idx += 1
    cap.release()

    keep = select_sharp_frames(scores, target=args.target, min_score=args.min_score)
    src_frames = [sampled_src[k] for k in keep]

    existing = sorted(Path(args.frames).glob("frame_*.png"))
    if len(existing) != len(src_frames):
        raise SystemExit(f"Recovered {len(src_frames)} frames but {args.frames} has "
                         f"{len(existing)}; stage 01 must have used different settings.")

    # Pass 2: verify each recovered source frame matches the PNG stage 01 wrote.
    wanted = set(src_frames)
    decoded = {}
    cap = cv2.VideoCapture(args.video)
    idx = 0
    while wanted:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            decoded[idx] = frame
            wanted.discard(idx)
        idx += 1
    cap.release()

    worst = 0.0
    for out_i, src in enumerate(src_frames):
        png = cv2.imread(str(existing[out_i]))
        diff = float(np.abs(png.astype(np.int16) - decoded[src].astype(np.int16)).mean())
        worst = max(worst, diff)
        if diff > MAX_MEAN_ABS_DIFF:
            raise SystemExit(f"{existing[out_i].name} doesn't match source frame {src} "
                             f"(mean abs diff {diff:.2f}).")

    cuts = args.cuts if args.cuts is not None else detect_cuts(args.video, args.scene_threshold)
    times = [src / fps for src in src_frames]
    episodes = assign_episodes(times, cuts)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["frame", "src_frame", "time_s", "episode"])
        for out_i, (src, t, ep) in enumerate(zip(src_frames, times, episodes)):
            w.writerow([out_i, src, f"{t:.3f}", ep])

    print(f"Verified {len(src_frames)} frames (worst mean abs diff {worst:.2f}).")
    print(f"Cuts (s): {', '.join(f'{c:.1f}' for c in cuts)}")
    for ep in sorted(set(episodes)):
        members = [i for i, e in enumerate(episodes) if e == ep]
        print(f"  episode {ep}: frames {members[0]}-{members[-1]} ({len(members)})")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
