# Novel View Synthesis — Robot Manipulation Scene

Reproducible pipeline producing ≥100 novel views (25 refs × 4) via gsplat+masks,
wild-gaussians, and ZeroNVS, plus held-out PSNR/SSIM/LPIPS.

See `docs/superpowers/specs/2026-06-14-novel-view-synthesis-design.md` for the
design and `docs/superpowers/plans/2026-06-14-novel-view-synthesis.md` for the
implementation plan.

## Install (Linux + NVIDIA GPU)
*Installed and run on Fedora distribution.*

Put the CUDA build toolchain in a conda env. The 3DGS extensions compile CUDA
kernels at install time, so **four versions must agree**: the NVIDIA driver
(the ceiling), the PyTorch wheel's bundled CUDA, the conda `nvcc`, and the host
GCC (old enough for nvcc to parse — GCC 15 is too new). The steps below pin all
four to a known-good set: driver ≥ 13.0, torch `cu130`, nvcc 13.0, GCC 13.

1. **NVIDIA driver** (system-level, once): e.g. Fedora `sudo dnf install akmod-nvidia`
   (via RPM Fusion), then reboot. Confirm with `nvidia-smi`; note its top-right
   "CUDA Version" — the max CUDA your driver supports (must be ≥ 13.0 for the
   versions below; if lower, substitute a matching `cuXXX` / `cuda-XX.X` set).
2. **Conda env with the CUDA 13.0 toolchain + matching PyTorch:**
   ```bash
   conda create -n nvs python=3.10 && conda activate nvs
   # nvcc + CUDA headers — install the components BY NAME: the `cuda-toolkit`
   # metapackage name collides with a pip package torch pulls in, so a plain
   # `conda install cuda-toolkit` silently no-ops.
   conda install -c "nvidia/label/cuda-13.0.0" "cuda-nvcc=13.0" "cuda-cudart-dev=13.0"
   # Host compiler nvcc can parse (GCC 15 fails with `__decay` undefined).
   conda install -c conda-forge "gcc_linux-64=13" "gxx_linux-64=13"
   pip install torch --index-url https://download.pytorch.org/whl/cu130
   pip install -r requirements.txt
   ```
3. **COLMAP:** easiest inside the env via `conda install -c conda-forge colmap`
   (request a `*cuda*` build for GPU SIFT, optional). Fedora's `dnf install colmap`
   also works but is typically CPU-only — fine for this dataset (~250 frames @ 480p).
3b. **COLMAP 4 env (SfM used for the final model):** COLMAP 4.2.1 registers all 250
   frames with consistent intrinsics, where 3.11 fragmented. Keep it separate so the
   `nvs` env's 3.11 stays reproducible for the June baseline:
   ```bash
   conda create -n colmap4 -c conda-forge "colmap=4.2.1=cpu*"
   ```
4. **`./setup.sh`** (run inside the activated `nvs` env) — clones SAM2 and ZeroNVS
   at pinned SHAs + weights; `pip install`s the gsplat wheel; and clones the gsplat
   repo at the matching tag for its `examples/simple_trainer.py` (the wheel ships
   the library but not the trainer), installing the example deps with
   `--no-build-isolation` (fused-ssim / fused-bilagrid import torch at build time).
5. **NerfBaselines env for Method B (wild-gaussians):** wild-gaussians needs
   CUDA 11.8 / Python 3.11 — incompatible with the `nvs` CUDA-13 env — so it runs
   in its own NerfBaselines-managed environment. Create a small orchestrator env:
   ```bash
   conda create -n nb python=3.11 -y && conda activate nb
   pip install "nerfbaselines>=1.2.0"
   ```
   Stage 04's wild-gaussians step runs from this `nb` env; `--backend conda` makes
   NerfBaselines auto-build the isolated CUDA-11.8 method env on first run.

## Run (single GPU, sequential)
**Input:** the source video is not tracked in git (it's large and `*.mp4` is
gitignored). Place it at `input/nvs_example_input_video.mp4` before running —
copy it from wherever you were given the dataset (e.g. `rsync`/`scp` it to the box).

```bash
# 01 — extract sharp, evenly-spaced frames
python scripts/01_extract_frames.py --video input/nvs_example_input_video.mp4 --out data/frames

# 02 — SAM2 arm masks (seed on frame 85, where the arm is largest/clearest;
# propagation is bidirectional, so one seed covers all frames)
python scripts/02_make_masks.py --frames data/frames --out masks \
    --ckpt third_party/sam2/checkpoints/sam2_hiera_large.pt \
    --cfg sam2_hiera_l.yaml --seed-frame 85 \
    --points 12,270 50,230 100,160 171,153 195,196 212,191 222,182 229,236 263,330 324,281 --labels 1 1 1 1 1 1 1 1 1 1

# 01b — map frames to source timestamps + episodes (the video is 9 spliced episodes)
python scripts/01b_frame_manifest.py --video input/nvs_example_input_video.mp4 \
    --frames data/frames --out data/frames_manifest.csv

# 03 — June baseline SfM (COLMAP 3.11, sequential; ~140/250 registered), `nvs` env
scripts/03_run_colmap.sh data/frames masks colmap

# 03a — final SfM (COLMAP 4.2.1, exhaustive; incremental + global mappers), `colmap4` env
conda activate colmap4
scripts/03a_sfm_experiment.sh data/frames masks sfm/c4
python scripts/03c_sfm_stats.py --sfm sfm/c4 --out outputs/sfm_stats.csv
conda activate nvs

# 09 — shared held-out (31) + reference (25) frames, from frames every model registered
python scripts/09_select_frames.py --models sfm/c4/incremental sfm/c4/global sfm/c4/global_vgc

# 04 — gsplat with arm masks in the loss + the shared held-out split (patched trainer)
RUN=c4_global; DATA=sfm/c4/global
python scripts/04_train_gsplat.py --data $DATA --out "outputs/gs-arm@$RUN" \
    --masks masks --heldout data/heldout.txt --device 0
# wild-gaussians runs from the `nb` env (conda activate nb); NerfBaselines builds
# its own CUDA-11.8 backend, so this step does NOT use the nvs env:
python scripts/04_train_wildgs.py --data $DATA --out outputs/wildgs --device 0

# 05 — held-out metrics, masked (outside the arm) and full-image
python scripts/05_eval_heldout.py --data $DATA \
    --ckpt "outputs/gs-arm@$RUN/ckpts/ckpt_29999_rank0.pt" --out "outputs/gs-arm@$RUN/eval"
# comparison sheets + table across runs
python scripts/08_make_grids.py --runs outputs/gs-arm@* --out outputs/comparisons

# 06 — 25 refs x 4 novel views, re-aimed at the scene (deliverable), plus a
# quality-vs-distance sweep for the report
python scripts/06_render_novel.py --data $DATA --preset deliverable \
    --ckpt "outputs/gs-arm@$RUN/ckpts/ckpt_29999_rank0.pt" --out "outputs/gs-arm@$RUN/novel"
python scripts/06_render_novel.py --data $DATA --preset sweep \
    --ckpt "outputs/gs-arm@$RUN/ckpts/ckpt_29999_rank0.pt" --out "outputs/gs-arm@$RUN/novel_sweep"

# 07 — ZeroNVS (stretch): sample its diffusion model for the same refs + target cameras.
# One-time env + weights (py3.8 / torch 2.0.1+cu118; ~25 GB free during setup):
#   scripts/setup_zeronvs.sh                       # env, submodule, weights
#   conda activate zeronvs                         # (conversion = one trusted load)
python scripts/07_run_zeronvs.py --novel "outputs/gs-arm@$RUN/novel" --out outputs/zeronvs
```

## Tests
`python -m pytest`   # pure-logic unit tests (no GPU required)

## Notes
- Default training is single GPU, sequential (Method C then Method B). Pass a
  different `--device` to each to use two GPUs.
- Remaining `TODO(verify)` markers (third-party CLI/version checks) are tracked with
  per-item status in `docs/gpu-verification-checklist.md`; list them anytime with
  `grep -rn "TODO(verify)" setup.sh scripts/`. ZeroNVS (stage 07) is deferred to
  future work — see that doc's item #3.
- The scene is mostly static with the robot arm as a transient foreground occluder;
  Method C masks it explicitly, Method B (wild-gaussians) models it as transient.


## Timing Estimations

_Estimates except where noted. **Measured this run (3080 Ti):** 01 ≈ 3 s, 02 ≈ 20 s
(compute only — SAM2 point-picking is separate human time)._

  ┌───────────────────┬────────────┬────────────────────────────────────────────────────────────────────┐
  │       Stage       │  Est. on   │                          Notes / variance                          │
  │                   │  3080 Ti   │                                                                    │
  ├───────────────────┼────────────┼────────────────────────────────────────────────────────────────────┤
  │ 01 extract +      │ ~3 sec     │ CPU-bound (decoding 7119 frames + Laplacian); not GPU              │
  │ sharpness         │            │                                                                    │
  ├───────────────────┼────────────┼────────────────────────────────────────────────────────────────────┤
  │ 02 SAM2 masks     │ ~20 sec    │ Interactive: your click + propagation over ~200 frames. Mostly     │
  │                   │            │ your time, not compute                                             │
  ├───────────────────┼────────────┼────────────────────────────────────────────────────────────────────┤
  │ 03 COLMAP SfM     │ 15–45 min  │ ⚠️  the wildcard — also the main failure point, not just time. GPU  │
  │                   │            │ SIFT (cuda colmap) is faster than CPU-only                         │
  ├───────────────────┼────────────┼────────────────────────────────────────────────────────────────────┤
  │ 04 gsplat (30k)   │ 25–45 min  │ Small images + modest frame count keep it brisk. ~10–15 min on a   │
  │                   │            │ 5090                                                               │
  ├───────────────────┼────────────┼────────────────────────────────────────────────────────────────────┤
  │ 04 wild-gaussians │ 1–2 hr     │ ⚠️  includes a one-time ~15–40 min env build (--backend conda       │
  │                   │ first time │ compiles the CUDA-11.8 stack) before training. Reruns ~30–60 min   │
  ├───────────────────┼────────────┼────────────────────────────────────────────────────────────────────┤
  │ 05 held-out       │ 2–5 min    │ Render held-out poses + PSNR/SSIM/LPIPS                            │
  │ metrics           │            │                                                                    │
  ├───────────────────┼────────────┼────────────────────────────────────────────────────────────────────┤
  │ 06 render 100     │ 2–5 min    │ Fast — just rasterizing                                            │
  │ orbits            │            │                                                                    │
  └───────────────────┴────────────┴────────────────────────────────────────────────────────────────────┘