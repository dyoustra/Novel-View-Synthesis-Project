#!/usr/bin/env bash
# Shared SfM helpers, sourced by 03_run_colmap.sh and 03a_sfm_experiment.sh.

# COLMAP's CLI binary is Qt-linked and inits a GUI platform even for headless
# commands; over SSH (no X display) that aborts. Force the offscreen platform.
export QT_QPA_PLATFORM=offscreen

# stage_colmap_masks MASK_DIR OUT_DIR
# COLMAP looks for each mask at <mask_path>/<image_filename>.png — i.e. the FULL
# image name plus a doubled ".png" (mask for frame_00000.png is frame_00000.png.png).
# Our SAM2 masks are named frame_00000.png, so point COLMAP at a staging dir of
# correctly-named symlinks. A name mismatch makes COLMAP SILENTLY skip masking
# (no error) and extract features on the arm — so this naming must be exact.
stage_colmap_masks() {
  local masks="$1" out="$2" masks_abs m
  rm -rf "$out"; mkdir -p "$out"
  masks_abs="$(cd "$masks" && pwd)"
  for m in "$masks_abs"/*.png; do
    ln -sfn "$m" "$out/$(basename "$m").png"
  done
}

# extract_features DB FRAMES [MASK_STAGING_DIR]
# GPU SIFT uses OpenGL (SiftGPU), which needs a display context unavailable over
# headless SSH. CPU SIFT is fast enough for 250 frames @ 480p.
extract_features() {
  local db="$1" frames="$2" cmasks="${3:-}"
  local mask_arg=()
  [ -n "$cmasks" ] && mask_arg=(--ImageReader.mask_path "$cmasks")
  colmap feature_extractor \
    --database_path "$db" \
    --image_path "$frames" \
    --ImageReader.single_camera 1 \
    --ImageReader.camera_model OPENCV \
    "$(gpu_off_flag feature_extractor)" 0 \
    "${mask_arg[@]}"
}

# gpu_off_flag COMMAND -> the option that disables GPU for that COLMAP command.
# COLMAP 4.x renamed SiftExtraction/SiftMatching.use_gpu to
# FeatureExtraction/FeatureMatching.use_gpu; ask the installed binary which it has.
gpu_off_flag() {
  local cmd="$1"
  colmap "$cmd" -h 2>&1 | grep -oE -- '--(Feature|Sift)(Extraction|Matching)\.use_gpu' | head -1
}

# finalize_model WORK FRAMES
# Mappers may split into several sub-models and number them by creation order, not
# size. Promote the model with the most registered images to sparse/0 (everything
# downstream reads sparse/0), symlink images/ next to it for gsplat, and write TXT.
finalize_model() {
  local work="$1" frames="$2" best="" best_n=-1 d idx n
  for d in "$work"/sparse/*/; do
    [ -e "$d/images.bin" ] || [ -e "$d/images.txt" ] || continue
    idx="$(basename "$d")"
    n="$(colmap model_analyzer --path "$d" 2>&1 | grep -oE 'Registered images: [0-9]+' | grep -oE '[0-9]+' || echo 0)"
    echo "  model $idx: ${n:-0} registered images"
    if [ "${n:-0}" -gt "$best_n" ]; then best_n="${n:-0}"; best="$idx"; fi
  done
  if [ -z "$best" ]; then
    echo "  no model produced in $work"
    return 0
  fi
  echo "Largest model: sparse/$best ($best_n registered images)"
  if [ "$best" != "0" ]; then
    mv "$work/sparse/0" "$work/sparse/_swap_tmp"
    mv "$work/sparse/$best" "$work/sparse/0"
    mv "$work/sparse/_swap_tmp" "$work/sparse/$best"
  fi
  ln -sfn "$(cd "$frames" && pwd)" "$work/images"
  colmap model_converter \
    --input_path "$work/sparse/0" \
    --output_path "$work/sparse/0" \
    --output_type TXT
}
