"""Stage 04 (Method C): train gsplat on the masked COLMAP dataset.

Usage:
  python scripts/04_train_gsplat.py --data sfm/c4/global_vgc --out outputs/gs-arm@c4_global_vgc \
      --masks masks --heldout data/heldout.txt --device 0
Defaults to the patched trainer (scripts/gsplat_trainer.py). Without --heldout it falls
back to gsplat's every-Nth split (--test-every).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nvs.validation import require_nonempty_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="colmap")
    p.add_argument("--out", default="outputs/gsplat")
    p.add_argument("--trainer", default=str(Path(__file__).with_name("gsplat_trainer.py")),
                   help="trainer script; the stock simple_trainer.py lacks --masks/--heldout")
    p.add_argument("--masks", help="dir of loss masks named like the images (white = keep)")
    p.add_argument("--heldout", help="file of image names to hold out (one per line)")
    p.add_argument("--viewer", action="store_true",
                   help="keep gsplat's web viewer running after training (blocks exit)")
    p.add_argument("--device", default="0")
    p.add_argument("--max-steps", type=int, default=30000)
    p.add_argument("--data-factor", type=int, default=1)
    # test_every: gsplat holds out every Nth image from training for validation;
    # stage 05 must use the same value so it evaluates genuinely held-out frames.
    p.add_argument("--test-every", type=int, default=8)
    args = p.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, args.trainer, "default",
        "--data_dir", args.data,
        "--data_factor", str(args.data_factor),
        "--result_dir", args.out,
        "--max_steps", str(args.max_steps),
        "--test-every", str(args.test_every),
    ]
    if args.masks:
        cmd += ["--loss-mask-dir", args.masks]
    if args.heldout:
        cmd += ["--heldout-list", args.heldout]
    if not args.viewer:
        cmd += ["--disable-viewer"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.device}
    # gsplat JIT-compiles its CUDA kernel at first use. On a conda CUDA toolchain the
    # headers live under targets/<arch>/include, which gsplat's build does NOT add, so
    # the compile fails with "cuda_runtime.h: No such file". Expose it via CPATH and set
    # CUDA_HOME for torch's build machinery.
    conda = os.environ.get("CONDA_PREFIX")
    if conda:
        env.setdefault("CUDA_HOME", conda)
        inc = str(Path(conda) / "targets" / "x86_64-linux" / "include")
        env["CPATH"] = inc + (os.pathsep + env["CPATH"] if env.get("CPATH") else "")
    # Restrict the CUDA build to the target GPU's arch: ~10x faster than compiling for
    # every arch, and avoids arches this toolchain mishandles. Auto-detect unless set.
    if "TORCH_CUDA_ARCH_LIST" not in env:
        try:
            import torch
            maj, minr = torch.cuda.get_device_capability(int(args.device))
            env["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{minr}"
        except Exception:
            pass
    print("Running:", " ".join(cmd), "with CUDA_VISIBLE_DEVICES=" + args.device)
    subprocess.run(cmd, check=True, env=env)

    require_nonempty_dir(Path(args.out) / "ckpts", "*.pt")
    print(f"gsplat training complete -> {args.out}")


if __name__ == "__main__":
    main()
