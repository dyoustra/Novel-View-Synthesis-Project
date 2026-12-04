#!/usr/bin/env bash
# Optional comparisons on top of scripts/run_pipeline.sh (run that first):
#   wild-gaussians  same poses, no masks (`nb` env; first run builds its CUDA 11.8 env), ~1 h
#   ZeroNVS         diffusion samples for the same references/cameras (`zeronvs` env from
#                   scripts/setup_zeronvs.sh), a few minutes
# Each is skipped with a message if its conda env doesn't exist.
# Usage: scripts/run_comparisons.sh
set -eo pipefail
cd "$(dirname "$0")/.."

DATA=sfm/c4/global
RUN="outputs/gs-arm@c4_global"
WG="outputs/wildgs@c4_global"

in_env() { local env="$1"; shift; conda run --no-capture-output -n "$env" "$@"; }
has_env() { conda env list | grep -q "^$1 "; }
stage() { echo; echo "=== $* ($(date +%H:%M:%S))"; }
[ -f "$RUN/novel/poses.json" ] || { echo "Run scripts/run_pipeline.sh first."; exit 1; }

if has_env nb; then
  stage "wild-gaussians: train (no masks, same held-out frames)"
  in_env nb python scripts/04_train_wildgs.py --data "$DATA" --heldout data/heldout.txt \
      --out "$WG" --device 0
  stage "wild-gaussians: evaluate outside the arm mask"
  PRED="$(mktemp -d)"
  tar xzf "$(ls "$WG"/train/predictions-*.tar.gz | tail -1)" -C "$PRED"
  in_env nb python scripts/nb_undistort_masks.py --data "$WG/dataset" --pred "$PRED" \
      --out "$WG/masks_undistorted"
  in_env nvs python scripts/05b_eval_predictions.py --pred "$PRED" \
      --masks "$WG/masks_undistorted" --out "$WG/eval"
  rm -rf "$PRED"
  in_env nvs python scripts/08_make_grids.py --runs "$RUN" "$WG" \
      --labels "ours: 3DGS + arm masks" "wild-gaussians (no masks)" --out outputs/comparisons_final
else
  echo "Skipping wild-gaussians: no 'nb' conda env (README Install, step 4)."
fi

if has_env zeronvs; then
  stage "ZeroNVS: diffusion samples for the same references and cameras"
  in_env zeronvs python scripts/07_run_zeronvs.py --novel "$RUN/novel" --out outputs/zeronvs
else
  echo "Skipping ZeroNVS: no 'zeronvs' conda env (run scripts/setup_zeronvs.sh)."
fi

stage "done"
