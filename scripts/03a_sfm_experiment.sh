#!/usr/bin/env bash
# Stage 03a: SfM with COLMAP 4.x — exhaustive matching, then three mappers.
#
# Features (with arm masks) and exhaustive matches are computed once; each mapper runs on
# its own copy of the database, in parallel:
#   incremental  colmap mapper (default 16° init angle)
#   global       colmap global_mapper (GLOMAP, merged into COLMAP 4)
#   global_vgc   colmap view_graph_calibrator, then global_mapper (estimates the focal
#                length first; the global mapper warns it needs a reasonable focal prior)
# Outputs <out>/<mapper>/{images, sparse/0, database.db, log.txt}, plus
# <out>/baseline -> the June COLMAP 3.11 model in colmap/ for comparison.
#
# Why COLMAP 4: on the same features, its verification keeps ~14% more pairs with full
# 3D geometry, and all three mappers agree on fx≈fy≈516 px; COLMAP 3.11 models had
# inconsistent focal lengths (fx/fy 353/308 and 714/525). See the spec's Phase 1 results.
#
# Run from the `colmap4` env. Usage: scripts/03a_sfm_experiment.sh data/frames masks sfm/c4
set -euo pipefail
source "$(dirname "$0")/lib_sfm.sh"

FRAMES="${1:-data/frames}"
MASKS="${2:-masks}"
OUT="${3:-sfm/c4}"

colmap -h 2>&1 | head -1 | grep -q "COLMAP 4" \
  || { echo "Needs COLMAP 4.x (activate the colmap4 env)"; exit 1; }

mkdir -p "$OUT"
# Link the optional first-attempt model (scripts/03_run_colmap.sh) for comparison, if it exists.
if [ -d colmap ] && [ ! -e "$OUT/baseline" ]; then ln -sfn "$(cd colmap && pwd)" "$OUT/baseline"; fi

echo "== features + exhaustive matching (shared)"
DB="$OUT/features.db"
rm -f "$DB"
stage_colmap_masks "$MASKS" "$OUT/colmap_masks"
start=$SECONDS
extract_features "$DB" "$FRAMES" "$OUT/colmap_masks" > "$OUT/extract.log" 2>&1
colmap exhaustive_matcher --database_path "$DB" \
  "$(gpu_off_flag exhaustive_matcher)" 0 > "$OUT/match.log" 2>&1
echo "  took $((SECONDS - start)) s"

run_mapper() {
  local name="$1" work="$OUT/$1"
  rm -rf "$work"; mkdir -p "$work/sparse"
  cp "$DB" "$work/database.db"
  {
    case "$name" in
      incremental)
        colmap mapper --database_path "$work/database.db" --image_path "$FRAMES" \
          --output_path "$work/sparse" ;;
      global)
        colmap global_mapper --database_path "$work/database.db" --image_path "$FRAMES" \
          --output_path "$work/sparse" ;;
      global_vgc)
        colmap view_graph_calibrator --database_path "$work/database.db" &&
        colmap global_mapper --database_path "$work/database.db" --image_path "$FRAMES" \
          --output_path "$work/sparse" ;;
    esac
  } > "$work/log.txt" 2>&1 || echo "  $name exited non-zero (see $work/log.txt)"
}

echo "== mapping (parallel): incremental, global, global_vgc"
start=$SECONDS
for m in incremental global global_vgc; do run_mapper "$m" & done
wait
echo "  took $((SECONDS - start)) s"

for m in incremental global global_vgc; do
  echo "== finalize $m"
  finalize_model "$OUT/$m" "$FRAMES"
done

echo "SfM done. Summarize with: python scripts/03c_sfm_stats.py --sfm $OUT"
