#!/usr/bin/env bash
# Core pipeline: video -> frames -> SAM2 arm masks -> COLMAP 4 poses -> 3DGS (arm masked out of
# the loss) -> held-out metrics -> 25 references x 4 novel views. ~15 min on an RTX 3080 Ti.
#
# Needs the `nvs` and `colmap4` conda envs (README "Install"); this script switches between
# them itself. Run from anywhere:  scripts/run_pipeline.sh
# Input video: input/nvs_example_input_video.mp4 (override with VIDEO=...).
set -eo pipefail
cd "$(dirname "$0")/.."

VIDEO="${VIDEO:-input/nvs_example_input_video.mp4}"
DATA=sfm/c4/global                      # camera poses from COLMAP 4's global mapper
RUN="outputs/gs-arm@c4_global"          # trained model, metrics, novel views
CKPT="$RUN/ckpts/ckpt_29999_rank0.pt"

in_env() { local env="$1"; shift; conda run --no-capture-output -n "$env" "$@"; }
stage() { echo; echo "=== $* ($(date +%H:%M:%S))"; }
[ -f "$VIDEO" ] || { echo "Missing input video: $VIDEO"; exit 1; }

stage "01 frames: ~250 sharp, evenly spaced frames + episode labels"
in_env nvs python scripts/01_extract_frames.py --video "$VIDEO" --out data/frames
in_env nvs python scripts/01b_frame_manifest.py --video "$VIDEO" --frames data/frames \
    --out data/frames_manifest.csv

stage "02 masks: SAM2 from 10 clicks on seed frame 85, propagated both directions"
in_env nvs python scripts/02_make_masks.py --frames data/frames --out masks \
    --ckpt third_party/sam2/checkpoints/sam2_hiera_large.pt --cfg sam2_hiera_l.yaml \
    --seed-frame 85 \
    --points 12,270 50,230 100,160 171,153 195,196 212,191 222,182 229,236 263,330 324,281 \
    --labels 1 1 1 1 1 1 1 1 1 1

stage "03 camera poses: COLMAP 4, arm-masked features, exhaustive matching, 3 mappers"
in_env colmap4 scripts/03a_sfm_experiment.sh data/frames masks sfm/c4

stage "held-out (31) and reference (25) frames, stratified by episode"
in_env nvs python scripts/09_select_frames.py \
    --models sfm/c4/incremental sfm/c4/global sfm/c4/global_vgc

stage "04 3DGS: gsplat, arm pixels excluded from the loss"
in_env nvs python scripts/04_train_gsplat.py --data "$DATA" --out "$RUN" \
    --masks masks --heldout data/heldout.txt --device 0

stage "05 held-out metrics (outside the arm mask) + comparison sheets"
in_env nvs python scripts/05_eval_heldout.py --data "$DATA" --ckpt "$CKPT" --out "$RUN/eval"
in_env nvs python scripts/08_make_grids.py --runs "$RUN" --out outputs/comparisons

stage "06 novel views: 25 references x 4 (plus a quality-vs-distance sweep)"
in_env nvs python scripts/06_render_novel.py --data "$DATA" --ckpt "$CKPT" \
    --preset deliverable --out "$RUN/novel"
in_env nvs python scripts/06_render_novel.py --data "$DATA" --ckpt "$CKPT" \
    --preset sweep --out "$RUN/novel_sweep"

stage "done"
echo "Novel views: $RUN/novel/    Metrics: $RUN/eval/metrics.json"
