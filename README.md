# Novel View Synthesis of a Robot Manipulation Scene

Renders a robot manipulation scene from camera viewpoints that aren't in the input video.
The video is a ~4-minute montage of 9 robot episodes; the robot arm is the only moving object.
The pipeline segments the arm with SAM2, recovers all 250 camera poses with COLMAP 4
(exhaustive matching + global mapper), and trains 3D Gaussian Splatting (`gsplat`) with the arm
excluded from the loss, then renders 25 reference frames × 4 novel viewpoints. Optional
comparisons: `wild-gaussians` (no masks) and ZeroNVS (single-image diffusion).

- **Report:** [`report/report.pdf`](report/report.pdf) (source `report/REPORT.md`; rebuild with `report/build.sh`)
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

```bash
scripts/run_pipeline.sh      # core: frames -> masks -> camera poses -> 3DGS -> metrics -> novel views (~15 min)
scripts/run_comparisons.sh   # optional: wild-gaussians (~1 h) and ZeroNVS; skips any env you didn't install
```

The scripts switch conda envs themselves. Each stage is a standalone script in `scripts/`;
open the run scripts for the exact commands.

| Stage | Script | What it does |
|---|---|---|
| 01 | `01_extract_frames.py`, `01b_frame_manifest.py` | ~250 sharp frames, labeled by episode |
| 02 | `02_make_masks.py` | SAM2 arm masks from 10 clicks on frame 85 |
| 03 | `03a_sfm_experiment.sh` | COLMAP 4 camera poses (arm-masked features, exhaustive matching, global mapper) |
| 04 | `04_train_gsplat.py` | 3DGS training with arm pixels excluded from the loss |
| 05 | `05_eval_heldout.py` | PSNR / SSIM / LPIPS on 31 held-out frames, outside the arm mask |
| 06 | `06_render_novel.py` | 25 references × 4 novel views |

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
