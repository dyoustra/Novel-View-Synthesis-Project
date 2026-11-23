#!/usr/bin/env bash
# Stage 03: COLMAP SfM (sequential matching) producing poses + sparse cloud
# in the layout gsplat expects: <workdir>/{images, sparse/0}.
# This is the baseline; scripts/03a_sfm_experiment.sh runs the matcher x mapper study.
#
# Usage: scripts/03_run_colmap.sh data/frames masks colmap
set -euo pipefail
source "$(dirname "$0")/lib_sfm.sh"

FRAMES="${1:-data/frames}"
MASKS="${2:-masks}"
WORK="${3:-colmap}"

mkdir -p "$WORK"
DB="$WORK/database.db"
# Start from a clean database: reusing a DB across different matchers leaves stale
# matches that corrupt later runs (e.g. exhaustive false matches lingering into a
# sequential re-run). Re-extracting features for ~250 frames is cheap.
rm -f "$DB"

CMASKS=""
if [ -d "$MASKS" ] && [ -n "$(ls -A "$MASKS" 2>/dev/null)" ]; then
  CMASKS="$WORK/colmap_masks"
  stage_colmap_masks "$MASKS" "$CMASKS"
fi
extract_features "$DB" "$FRAMES" "$CMASKS"

# Matching strategy. Sequential (default) matches temporally-near frames. In June,
# exhaustive (all pairs) collapsed the model to 2 images; that was attributed to
# false matches from repetitive texture (floor planks, court lines, stickers), but the
# same run also hit the init-pair angle failure, so the cause is unconfirmed — see
# 03a_sfm_experiment.sh. Set VOCAB_TREE to enable loop detection, which adds a few
# retrieved long-range pairs to bridge hard cuts.
MATCHER="${MATCHER:-sequential}"
MATCH_ARGS=(--database_path "$DB" --SiftMatching.use_gpu 0)
if [ "$MATCHER" = "sequential" ] && [ -n "${VOCAB_TREE:-}" ]; then
  MATCH_ARGS+=(--SequentialMatching.loop_detection 1
               --SequentialMatching.vocab_tree_path "$VOCAB_TREE")
fi
colmap "${MATCHER}_matcher" "${MATCH_ARGS[@]}"

# Fresh model dir so a re-run doesn't mix stale sub-models with new ones.
rm -rf "$WORK/sparse"
mkdir -p "$WORK/sparse"
colmap mapper \
  --database_path "$DB" \
  --image_path "$FRAMES" \
  --output_path "$WORK/sparse"

finalize_model "$WORK" "$FRAMES"
echo "COLMAP done. Validate registration rate with nvs.colmap_io + nvs.validation."
