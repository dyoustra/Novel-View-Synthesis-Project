#!/usr/bin/env bash
# Build the `zeronvs` env for stage 07 (diffusion sampling only) and fetch + convert weights.
#
# Lean by design: the full ZeroNVS requirements target per-image NeRF distillation
# (tiny-cuda-nn, nerfacc, nvdiffrast, xformers, ...). Sampling only needs the zero123/ldm
# model code, pinned here to versions that work with torch 2.0.1 (zero123's own
# requirements.txt pins torch 1.12 / pytorch-lightning 1.4).
#
# Needs ~25 GB free during setup (15.5 GB release checkpoint + 5 GB converted weights);
# the release checkpoint can be deleted after conversion.
# Usage (from the repo root, after ./setup.sh cloned third_party/ZeroNVS):
#   scripts/setup_zeronvs.sh
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ZN="$ROOT/third_party/ZeroNVS"
source ~/.conda/etc/profile.d/conda.sh 2>/dev/null || eval "$(conda shell.bash hook)"

# The submodule URL is SSH (git@github.com:...); rewrite to HTTPS for this command only.
git -C "$ZN" -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive

conda env list | grep -q "^zeronvs " || conda create -y -n zeronvs python=3.8 pip
conda activate zeronvs
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
pip install "numpy<1.25" "pytorch-lightning==1.9.5" einops "omegaconf==2.3.0" scikit-image \
  taming-transformers-rom1504 "kornia==0.6.12" "transformers==4.30.2" "diffusers==0.21.4" \
  matplotlib opencv-python-headless ftfy regex tqdm "huggingface_hub<0.25" lpips gdown \
  "git+https://github.com/openai/CLIP.git"
pip install -e "$ZN/zeronvs_diffusion/zero123" --no-deps

# Released M_6DoF+1 checkpoint (link from third_party/ZeroNVS/README.md), then a one-time
# conversion to pure tensors so stage 07 can load with weights_only=True.
[ -f "$ZN/zeronvs_weights.pt" ] || {
  [ -f "$ZN/zeronvs.ckpt" ] || gdown --continue --fuzzy \
    "https://drive.google.com/file/d/17WEMfs2HABJcdf4JmuIM3ti0uz37lSZg/view?usp=sharing" -O "$ZN/zeronvs.ckpt"
  python "$ROOT/scripts/zeronvs_convert_checkpoint.py"
}
python -c "import torch; print('zeronvs env ready; cuda:', torch.cuda.is_available())"
