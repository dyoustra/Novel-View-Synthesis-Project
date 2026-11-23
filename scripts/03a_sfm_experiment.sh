#!/usr/bin/env bash
# Stage 03a: SfM study — {sequential+loop, exhaustive} matching x {COLMAP, GLOMAP} mapping.
#
# Features are extracted once (with arm masks) and shared, so matcher and mapper are the
# only variables. Each run gets its own copy of the database because mappers can write
# to it. Outputs <out>/<matcher>_<mapper>/{images, sparse/0, database.db, log.txt},
# plus <out>/baseline -> the existing colmap/ dir for comparison.
#
# Run from the `nvs` env (COLMAP); GLOMAP runs from its own env via `conda run`.
# Usage: scripts/03a_sfm_experiment.sh data/frames masks sfm
set -euo pipefail
source "$(dirname "$0")/lib_sfm.sh"

FRAMES="${1:-data/frames}"
MASKS="${2:-masks}"
OUT="${3:-sfm}"
VOCAB_TREE="${VOCAB_TREE:-third_party/vocab_tree_flickr100K_words32K.bin}"
# COLMAP's default is 16°; this video's straight-in camera motion never reaches it.
INIT_ANGLE="${INIT_ANGLE:-8}"
GLOMAP_ENV="${GLOMAP_ENV:-glomap}"

mkdir -p "$OUT"
[ -e "$OUT/baseline" ] || ln -sfn "$(cd colmap && pwd)" "$OUT/baseline"

echo "== features (shared)"
FEAT_DB="$OUT/features.db"
rm -f "$FEAT_DB"
stage_colmap_masks "$MASKS" "$OUT/colmap_masks"
extract_features "$FEAT_DB" "$FRAMES" "$OUT/colmap_masks"

for MATCHER in seq_loop exhaustive; do
  echo "== matching: $MATCHER"
  DB="$OUT/$MATCHER.db"
  cp "$FEAT_DB" "$DB"
  start=$SECONDS
  if [ "$MATCHER" = "seq_loop" ]; then
    colmap sequential_matcher --database_path "$DB" --SiftMatching.use_gpu 0 \
      --SequentialMatching.loop_detection 1 \
      --SequentialMatching.vocab_tree_path "$VOCAB_TREE"
  else
    colmap exhaustive_matcher --database_path "$DB" --SiftMatching.use_gpu 0
  fi
  echo "  $MATCHER matching took $((SECONDS - start)) s"

  for MAPPER in colmap glomap; do
    WORK="$OUT/${MATCHER}_${MAPPER}"
    echo "== mapping: $WORK"
    rm -rf "$WORK"; mkdir -p "$WORK/sparse"
    cp "$DB" "$WORK/database.db"
    start=$SECONDS
    {
      if [ "$MAPPER" = "colmap" ]; then
        colmap mapper --database_path "$WORK/database.db" --image_path "$FRAMES" \
          --output_path "$WORK/sparse" --Mapper.init_min_tri_angle "$INIT_ANGLE"
      else
        conda run --no-capture-output -n "$GLOMAP_ENV" glomap mapper \
          --database_path "$WORK/database.db" --image_path "$FRAMES" \
          --output_path "$WORK/sparse"
      fi
    } > "$WORK/log.txt" 2>&1 || echo "  mapper exited non-zero (see $WORK/log.txt)"
    echo "  mapping took $((SECONDS - start)) s"
    finalize_model "$WORK" "$FRAMES"
  done
done

echo "SfM experiment done. Summarize with scripts/03c_sfm_stats.py."
