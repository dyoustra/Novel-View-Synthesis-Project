# Novel View Synthesis of a Robot Manipulation Scene

Renders a robot manipulation scene from camera viewpoints that aren't in the input video.
The video is a ~4-minute montage of 9 robot episodes; the robot arm is the only moving object.
The pipeline segments the arm with SAM2, recovers all 250 camera poses with COLMAP 4
(exhaustive matching + global mapper), and trains 3D Gaussian Splatting (`gsplat`) with the arm
excluded from the loss, then renders 25 reference frames × 4 novel viewpoints. Optional
comparisons: `wild-gaussians` (no masks) and ZeroNVS (single-image diffusion).

- **Report:** `report/REPORT.md` (build the PDF with `report/build.sh`)
- **Interactive viewer** of the final reconstruction: <https://nvs.dannyyoustra.com>
- **Headline result:** 31.1 dB PSNR / 0.933 SSIM / 0.112 LPIPS on 31 held-out frames, measured
  outside the arm mask

## Requirements

- Linux with an NVIDIA GPU and conda. Tested on Fedora, RTX 3080 Ti (12 GB), driver supporting CUDA 13.0.
- ~40 GB free disk for the core pipeline (+25 GB if you set up the optional ZeroNVS comparison).
- The input video from the assignment, placed at `input/nvs_example_input_video.mp4`
  (not tracked in git).

## Install

Each tool gets its own conda environment because their CUDA versions conflict.

**Core (required):**

1. **NVIDIA driver** (once, system-level), e.g. on Fedora `sudo dnf install akmod-nvidia`, then reboot.
   `nvidia-smi` should report CUDA ≥ 13.0. With an older driver, swap the `cu130` / `13.0`
   versions below for ones your driver supports.
2. **`nvs` env** (gsplat, SAM2, evaluation). The 3DGS kernels compile at first use, so the
   driver, PyTorch's CUDA, `nvcc`, and the host GCC must agree; this pins a known-good set:
   ```bash
   conda create -n nvs python=3.10 -y && conda activate nvs
   # nvcc + headers by name (a plain `conda install cuda-toolkit` silently no-ops here)
   conda install -y -c "nvidia/label/cuda-13.0.0" "cuda-nvcc=13.0" "cuda-cudart-dev=13.0"
   conda install -y -c conda-forge "gcc_linux-64=13" "gxx_linux-64=13"   # GCC 15 is too new for nvcc
   pip install torch --index-url https://download.pytorch.org/whl/cu130
   pip install -r requirements.txt
   ./setup.sh   # gsplat 1.5.3 + its example trainer, SAM2 + checkpoints, ZeroNVS source
   ```
3. **`colmap4` env** (structure-from-motion):
   ```bash
   conda create -n colmap4 -y -c conda-forge "colmap=4.2.1=cpu*"
   ```

**Optional comparisons:**

4. **`nb` env** for `wild-gaussians` (via NerfBaselines, which builds its own CUDA 11.8 env on
   first run, ~15–40 min):
   ```bash
   conda create -n nb python=3.11 -y && conda activate nb && pip install "nerfbaselines>=1.2.0"
   ```
5. **ZeroNVS** sampling env + weights (downloads a 15.5 GB checkpoint, converted once to a
   5 GB weights-only file): `scripts/setup_zeronvs.sh`

## Run

Run from the repo root. The comment on each stage says which env to activate.

**Core pipeline** (produces the report's main results and the 25 × 4 novel views):

```bash
# [nvs] 01: ~250 sharp, evenly spaced frames; 01b: map frames to timestamps + episodes
python scripts/01_extract_frames.py --video input/nvs_example_input_video.mp4 --out data/frames
python scripts/01b_frame_manifest.py --video input/nvs_example_input_video.mp4 \
    --frames data/frames --out data/frames_manifest.csv

# [nvs] 02: SAM2 arm masks from 10 clicks on seed frame 85, propagated both directions
python scripts/02_make_masks.py --frames data/frames --out masks \
    --ckpt third_party/sam2/checkpoints/sam2_hiera_large.pt --cfg sam2_hiera_l.yaml \
    --seed-frame 85 \
    --points 12,270 50,230 100,160 171,153 195,196 212,191 222,182 229,236 263,330 324,281 \
    --labels 1 1 1 1 1 1 1 1 1 1

# [colmap4] 03a: SfM with arm-masked features, exhaustive matching, and three mappers
scripts/03a_sfm_experiment.sh data/frames masks sfm/c4

# [nvs] 09: shared held-out (31) and reference (25) frame lists, stratified by episode
python scripts/09_select_frames.py --models sfm/c4/incremental sfm/c4/global sfm/c4/global_vgc

# [nvs] 04: train gsplat on the global-mapper poses, arm masked out of the loss
python scripts/04_train_gsplat.py --data sfm/c4/global --out "outputs/gs-arm@c4_global" \
    --masks masks --heldout data/heldout.txt --device 0

# [nvs] 05: held-out metrics (masked + full-image) and comparison sheets
python scripts/05_eval_heldout.py --data sfm/c4/global \
    --ckpt "outputs/gs-arm@c4_global/ckpts/ckpt_29999_rank0.pt" --out "outputs/gs-arm@c4_global/eval"
python scripts/08_make_grids.py --runs "outputs/gs-arm@c4_global" --out outputs/comparisons

# [nvs] 06: 25 references × 4 novel views (plus a quality-vs-distance sweep)
python scripts/06_render_novel.py --data sfm/c4/global --preset deliverable \
    --ckpt "outputs/gs-arm@c4_global/ckpts/ckpt_29999_rank0.pt" --out "outputs/gs-arm@c4_global/novel"
python scripts/06_render_novel.py --data sfm/c4/global --preset sweep \
    --ckpt "outputs/gs-arm@c4_global/ckpts/ckpt_29999_rank0.pt" --out "outputs/gs-arm@c4_global/novel_sweep"
```

**Optional comparisons:**

```bash
# wild-gaussians (no masks): [nb] train, [nb] undistort masks to its cameras, [nvs] evaluate
python scripts/04_train_wildgs.py --data sfm/c4/global --heldout data/heldout.txt \
    --out "outputs/wildgs@c4_global" --device 0
mkdir -p /tmp/wgp && tar xzf "outputs/wildgs@c4_global/train/predictions-70000.tar.gz" -C /tmp/wgp
python scripts/nb_undistort_masks.py --data "outputs/wildgs@c4_global/dataset" --pred /tmp/wgp \
    --out "outputs/wildgs@c4_global/masks_undistorted"
python scripts/05b_eval_predictions.py --pred /tmp/wgp \
    --masks "outputs/wildgs@c4_global/masks_undistorted" --out "outputs/wildgs@c4_global/eval"
python scripts/08_make_grids.py --runs "outputs/gs-arm@c4_global" "outputs/wildgs@c4_global" \
    --labels "ours: 3DGS + arm masks" "wild-gaussians (no masks)" --out outputs/comparisons_final

# [zeronvs] ZeroNVS: sample the diffusion model for the same references and target cameras
python scripts/07_run_zeronvs.py --novel "outputs/gs-arm@c4_global/novel" --out outputs/zeronvs

# [nvs] first-attempt SfM for comparison (COLMAP 3.11 from `conda install -c conda-forge colmap`,
# sequential matching; registers ~140/250 frames)
scripts/03_run_colmap.sh data/frames masks colmap
# [colmap4] SfM statistics (registration, reprojection error, per-episode coverage)
python scripts/03c_sfm_stats.py --sfm sfm/c4 --out outputs/sfm_stats.csv

# [nvs] web viewer data; build and deploy steps are in web/README.md
python scripts/10_export_web.py --data sfm/c4/global \
    --ckpt "outputs/gs-arm@c4_global/ckpts/ckpt_29999_rank0.pt" \
    --novel "outputs/gs-arm@c4_global/novel" --zeronvs outputs/zeronvs --out outputs/web_export
```

## Outputs

| Path | Contents |
|---|---|
| `outputs/gs-arm@c4_global/novel/` | **The 25 × 4 novel views** (`ref<frame>_view<k>.png`), the undistorted references, `poses.json`, contact sheets |
| `outputs/gs-arm@c4_global/eval/metrics.json` | Held-out PSNR / SSIM / LPIPS per frame and mean (masked and full-image) |
| `outputs/comparisons*/` | Held-out comparison sheets and `heldout_table.csv` |
| `outputs/gs-arm@c4_global/ckpts/` | Trained 3DGS checkpoint |
| `sfm/c4/<mapper>/sparse/0/` | Camera poses + sparse point cloud (COLMAP format) |
| `outputs/zeronvs/` | ZeroNVS samples for the same references and cameras (optional) |

## Repository layout

- `scripts/`: one script per pipeline stage (numbered as above), plus setup and figure scripts
- `nvs/`: pure-Python helpers (frame selection, COLMAP parsing, metrics, pose math), unit-tested in `tests/`
- `report/`: report source, figures, bibliography, PDF build
- `web/`: the interactive viewer (three.js + Spark)

## Tests

`python -m pytest` runs the pure-logic unit tests (no GPU needed).

## Runtimes (measured on an RTX 3080 Ti)

| Stage | Time |
|---|---|
| 01 frame extraction | ~3 s |
| 02 SAM2 masks | ~20 s (plus choosing the clicks) |
| 03a SfM (CPU) | ~5.5 min |
| 04 gsplat training | ~6 min |
| 05 / 06 evaluation and rendering | under a minute each |
| wild-gaussians (optional) | ~56 min training, plus a one-time env build |
| ZeroNVS sampling (optional) | a few seconds per reference |
