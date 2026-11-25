"""One-time: convert the released ZeroNVS Lightning checkpoint into a pure-tensor weights file.

The release (zeronvs.ckpt, official link in third_party/ZeroNVS/README.md) embeds a pickled
PyTorch Lightning ModelCheckpoint callback, so torch.load(weights_only=True) rejects it.
Fully unpickling a file can execute code; we do it exactly once here, deliberately, for this
trusted source, and save only tensors. Afterwards stage 07 loads with weights_only=True.

The EMA weights are folded into the model (as zero123_guidance.load_model_from_config does)
and the optimizer state / EMA copy / callback are dropped: ~15.5 GB -> ~4-5 GB.

Run from the `zeronvs` env:
  python scripts/zeronvs_convert_checkpoint.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ZN = Path(__file__).resolve().parents[1] / "third_party/ZeroNVS"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=str(ZN / "zeronvs.ckpt"))
    p.add_argument("--dst", default=str(ZN / "zeronvs_weights.pt"))
    p.add_argument("--config", default=str(ZN / "zeronvs_config.yaml"))
    args = p.parse_args()

    sys.path.insert(0, str(ZN / "zeronvs_diffusion/zero123"))
    from omegaconf import OmegaConf
    from ldm.util import instantiate_from_config

    config = OmegaConf.load(args.config)
    config.model.params.conditioning_config.params.depth_model_name = None
    model = instantiate_from_config(config.model)
    ckpt = torch.load(args.src, map_location="cpu", weights_only=False)  # the one trusted load
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    print(f"loaded: {len(missing)} missing, {len(unexpected)} unexpected keys")
    del ckpt
    if model.use_ema:
        model.model_ema.copy_to(model.model)
        del model.model_ema
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("model_ema.")}
    torch.save({"state_dict": sd, "ema_applied": True}, args.dst)
    gb = Path(args.dst).stat().st_size / 1e9
    print(f"wrote {args.dst} ({len(sd)} tensors, {gb:.2f} GB)")
    # Verify the safe path works on the output.
    torch.load(args.dst, map_location="cpu", weights_only=True)
    print("verified: loads with weights_only=True")


if __name__ == "__main__":
    main()
