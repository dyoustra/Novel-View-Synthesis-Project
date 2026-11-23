"""Stage 03c: summarize every SfM run under sfm/ into one comparison table.

Per run: frames registered in the largest model, number of models, registration rate
(vs. the 80% gate in nvs.validation), mean reprojection error, mean track length,
3D point count, and registered/total frames per episode.

Run from the `nvs` env (needs `colmap model_analyzer`).
Usage:
  python scripts/03c_sfm_stats.py --sfm sfm --manifest data/frames_manifest.csv \
      --out outputs/sfm_stats.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nvs.colmap_io import parse_images_txt
from nvs.episodes import coverage_by_episode
from nvs.validation import require_registration_rate

ANALYZER_FIELDS = {
    "points": r"Points:\s*([0-9]+)",
    "track_len": r"Mean track length:\s*([0-9.]+)",
    "reproj_px": r"Mean reprojection error:\s*([0-9.]+)",
}


def analyze(model_dir: Path) -> dict[str, float]:
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    log = subprocess.run(["colmap", "model_analyzer", "--path", str(model_dir)],
                         capture_output=True, text=True, env=env).stderr
    out = {}
    for key, pat in ANALYZER_FIELDS.items():
        m = re.search(pat, log)
        out[key] = float(m.group(1)) if m else float("nan")
    return out


def frame_number(name: str) -> int:
    return int(name.split("_")[1].split(".")[0])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sfm", default="sfm")
    p.add_argument("--manifest", default="data/frames_manifest.csv")
    p.add_argument("--out", default="outputs/sfm_stats.csv")
    args = p.parse_args()

    with open(args.manifest) as f:
        episode_of = {int(r["frame"]): int(r["episode"]) for r in csv.DictReader(f)}
    total = len(episode_of)
    episodes = sorted(set(episode_of.values()))

    rows = []
    for run in sorted(d for d in Path(args.sfm).iterdir() if (d / "sparse").is_dir()):
        models = [m for m in (run / "sparse").iterdir()
                  if (m / "images.bin").exists() or (m / "images.txt").exists()]
        images_txt = run / "sparse/0/images.txt"
        registered = ({frame_number(pp.name) for pp in parse_images_txt(images_txt)}
                      if images_txt.exists() else set())
        rate = len(registered) / total
        try:
            require_registration_rate(rate)
            gate = "pass"
        except RuntimeError:
            gate = "fail"
        stats = analyze(run / "sparse/0") if registered else {k: float("nan") for k in ANALYZER_FIELDS}
        cov = coverage_by_episode(registered, episode_of)
        row = {"run": run.name, "registered": len(registered), "models": len(models),
               "rate": round(rate, 3), "gate_80": gate, **stats}
        row.update({f"ep{e}": f"{cov[e][0]}/{cov[e][1]}" for e in episodes})
        rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    cols = list(rows[0])
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(wd) for c, wd in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(wd) for c, wd in zip(cols, widths)))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
