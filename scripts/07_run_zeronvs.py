"""Stage 07 (stretch): ZeroNVS novel views by sampling its diffusion model directly.

Full ZeroNVS distills a NeRF per image with score distillation (~3 h/image on an A100).
This samples the same diffusion model once per target view instead (seconds each): the
model sees one reference image + a relative camera and imagines the novel view. Views
are NOT mutually consistent (no 3D model) — it's a qualitative "what does a generative
prior fill in?" comparison against 3DGS, notably for regions the arm always hid.

Inputs come from stage 06 (<novel>/poses.json + ref*_orig.png), so ZeroNVS gets exactly
the same reference images and target cameras as gsplat. Camera conditioning reproduces
ZeroNVS's `7dof_quantile_scale` (zero123_guidance.get_cond_from_known_camera):
relative pose inv(cond_c2w) @ target_c2w with translation divided by the 20th-percentile
scene depth — here from real SfM depth, in the poses' own units — plus FOV (rad, sin, cos).

Run from the `zeronvs` env (py3.8, torch 2.0.1+cu118).
Usage:
  python scripts/07_run_zeronvs.py --novel outputs/gs-arm@c4_global/novel --out outputs/zeronvs \
      --refs frame_00019.png frame_00083.png ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ZN = ROOT / "third_party/ZeroNVS"

# OpenCV camera axes (ours: x right, y down, z forward) -> OpenGL/threestudio (y up, z back).
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def load_model(config_path: Path, ckpt_path: Path, device: str, trust_checkpoint: bool):
    import pickle

    from omegaconf import OmegaConf
    from ldm.util import instantiate_from_config

    config = OmegaConf.load(config_path)
    config.model.params.conditioning_config.params.depth_model_name = None  # scale is supplied
    model = instantiate_from_config(config.model)
    # weights_only=True refuses arbitrary pickled objects (which can execute code). Lightning
    # checkpoints sometimes embed such objects; then require an explicit opt-in.
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=not trust_checkpoint)
    except pickle.UnpicklingError as e:
        raise SystemExit(f"{ckpt_path} contains non-tensor pickled objects ({e}). If you trust "
                         "its source, rerun with --trust-checkpoint.") from e
    sd = ckpt["state_dict"]
    del ckpt
    model.load_state_dict(sd, strict=False)
    del sd
    if model.use_ema:  # as in zero123_guidance.load_model_from_config
        model.model_ema.copy_to(model.model)
        del model.model_ema
    # Unlike the SDS code path (vram_O), keep the VAE decoder: we decode samples to images.
    return model.eval().to(device), config


def camera_vector(config, cond_c2w, target_c2ws, fov_deg, scale, device):
    from ldm.data import common

    B = len(target_c2ws)
    batch = {
        "cond_cam2world": torch.tensor(np.stack([cond_c2w] * B), dtype=torch.float32),
        "target_cam2world": torch.tensor(np.stack(target_c2ws), dtype=torch.float32),
        "fov_deg": torch.full((B,), float(fov_deg)),
    }
    T = common.compute_T(config.model.params.conditioning_config, None, batch, precomputed_scale=scale)
    return T[:, None, :].to(device)


@torch.no_grad()
def sample(model, scheduler, ref_rgb, T, guidance: float, steps: int, seed: int, device: str):
    img = torch.from_numpy(ref_rgb).permute(2, 0, 1)[None].float().to(device) * 2 - 1
    c_crossattn = model.get_learned_conditioning(img)
    c_concat = model.encode_first_stage(img).mode()
    B = T.shape[0]
    clip_emb = model.cc_projection(torch.cat([c_crossattn.repeat(B, 1, 1), T], dim=-1))
    cond = {  # classifier-free guidance: [unconditional, conditional]
        "c_crossattn": [torch.cat([torch.zeros_like(clip_emb), clip_emb])],
        "c_concat": [torch.cat([torch.zeros_like(c_concat).repeat(B, 1, 1, 1), c_concat.repeat(B, 1, 1, 1)])],
    }
    g = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((B, 4, 32, 32), device=device, generator=g)
    scheduler.set_timesteps(steps)
    for t in scheduler.timesteps:
        x_in = torch.cat([latents] * 2)
        t_in = torch.cat([t.reshape(1).repeat(B)] * 2).to(device)
        uncond, condn = model.apply_model(x_in, t_in, cond).chunk(2)
        latents = scheduler.step(uncond + guidance * (condn - uncond), t, latents, eta=1.0)["prev_sample"]
    out = (model.decode_first_stage(latents) * 0.5 + 0.5).clamp(0, 1)
    return out.permute(0, 2, 3, 1).cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--novel", required=True, help="stage 06 output dir (poses.json, ref*_orig.png)")
    p.add_argument("--out", required=True)
    p.add_argument("--refs", nargs="*", help="reference image names (default: all in poses.json)")
    p.add_argument("--ckpt", default=str(ZN / "zeronvs.ckpt"))
    p.add_argument("--config", default=str(ZN / "zeronvs_config.yaml"))
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scale-mult", type=float, default=1.0, help="multiply the depth-q20 scale")
    p.add_argument("--convention", choices=["opengl", "opencv"], default="opengl",
                   help="camera axes the model expects (verify with --identity-check)")
    p.add_argument("--identity-check", action="store_true",
                   help="also sample the reference pose itself (should resemble the reference)")
    p.add_argument("--trust-checkpoint", action="store_true",
                   help="allow full unpickling of the checkpoint (only for a trusted source)")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    sys.path.insert(0, str(ZN / "zeronvs_diffusion/zero123"))
    from diffusers import DDIMScheduler

    poses = json.loads((Path(args.novel) / "poses.json").read_text())
    refs = args.refs or sorted(poses)
    model, config = load_model(Path(args.config), Path(args.ckpt), args.device, args.trust_checkpoint)
    p_ = config.model.params
    scheduler = DDIMScheduler(p_.timesteps, p_.linear_start, p_.linear_end, beta_schedule="scaled_linear",
                              clip_sample=False, set_alpha_to_one=False, steps_offset=1)
    conv = (lambda m: np.asarray(m) @ CV_TO_GL) if args.convention == "opengl" else np.asarray

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in refs:
        info = poses[name]
        stem = "ref" + name.split("_")[1].split(".")[0]
        ref = cv2.cvtColor(cv2.imread(str(Path(args.novel) / f"{stem}_orig.png")), cv2.COLOR_BGR2RGB)
        ref256 = cv2.resize(ref, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        cond = conv(info["ref_c2w_normalized"])
        targets = [conv(m) for m in info["c2w_normalized"]]
        if args.identity_check:
            targets = [cond] + targets
        T = camera_vector(config, cond, targets, info["fov_y_deg"],
                          info["depth_q20"] * args.scale_mult, args.device)
        imgs = sample(model, scheduler, ref256, T, args.guidance, args.steps, args.seed, args.device)
        labels = (["identity"] if args.identity_check else []) + [f"view{k}" for k in range(len(info["c2w_normalized"]))]
        for lab, im in zip(labels, imgs):
            cv2.imwrite(str(out / f"{stem}_{lab}.png"), cv2.cvtColor((im * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        rows.append(np.hstack([ref256] + list(imgs)))
        print(f"{name}: {len(imgs)} samples (scale {info['depth_q20'] * args.scale_mult:.3f}, fov_y {info['fov_y_deg']:.1f})")
    sheet = (np.vstack(rows) * 255).astype(np.uint8)
    cv2.imwrite(str(out / "sheet.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"wrote {out / 'sheet.png'}")


if __name__ == "__main__":
    main()
