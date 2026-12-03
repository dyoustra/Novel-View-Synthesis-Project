"""Pipeline figure for the report, section (a). Edit the box text below to match the report.

Writes report/figures/fig_pipeline.pdf (vector, for Overleaf) and .png (for the Markdown draft).
Thumbnails come from report/figures/pipeline_thumbs/.

Usage (any env with matplotlib): python scripts/make_pipeline_figure.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report/figures"
THUMBS = FIG / "pipeline_thumbs"

MAIN = "#1f3b5c"      # our method
LIGHT = "#8a96a3"     # comparison baselines
MASK = "#c2338a"      # arm masks
FILL_MAIN, FILL_LIGHT, FILL_MASK = "#eef3f9", "#f5f6f7", "#fbeef6"

fig, ax = plt.subplots(figsize=(16, 7.6))
ax.set_xlim(0, 16)
ax.set_ylim(0, 7.6)
ax.axis("off")


def box(x, y, w, h, title, body, color, fill, thumb=None, thumb_h=1.45, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fill, ec=color, lw=1.6, ls="--" if dashed else "-"))
    top = y + h - 0.12
    if thumb:
        img = plt.imread(THUMBS / thumb)
        ih, iw = img.shape[:2]
        tw = min(w - 0.3, thumb_h * iw / ih)
        th = tw * ih / iw
        ax.imshow(img, extent=(x + (w - tw) / 2, x + (w + tw) / 2, top - th, top), zorder=3)
        top -= th + 0.08
    ax.text(x + w / 2, top - 0.02, title, ha="center", va="top", fontsize=11, weight="bold", color=color)
    ax.text(x + w / 2, top - 0.34, body, ha="center", va="top", fontsize=8.6, color="#333", linespacing=1.35)
    return (x, y, w, h)


def arrow(p, q, color, dashed=False, label=None, label_xy=None, rad=0.0, lw=1.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
                                 ls=(0, (4, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2, zorder=2))
    if label:
        ax.text(*(label_xy or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)), label, fontsize=8,
                color=color, ha="center", va="center", style="italic",
                bbox=dict(fc="white", ec="none", pad=0.6))


# ---- main pipeline (top row) ----
yT, hT = 4.0, 3.45
video = box(0.15, yT, 2.45, hT, "Input video", "237 s, 30 fps, 480×480\n9 robot episodes\n(hard cuts)", MAIN, FILL_MAIN, "video.png")
frames = box(3.0, yT, 2.45, hT, "01 Frame selection", "sharpest frame per bin\n→ 250 frames (≈1/s)\nepisode labels from\ncut detection", MAIN, FILL_MAIN, None)
sfm = box(5.85, yT, 2.85, hT, "03 Structure-from-Motion", "COLMAP 4.2.1: SIFT → exhaustive\nmatching → global mapper\n→ all 250 camera poses\n+ sparse 3D points", MAIN, FILL_MAIN, "sfm.png")
gs = box(9.1, yT, 2.75, hT, "04 3D Gaussian Splatting", "gsplat, 30k steps\narm pixels excluded\nfrom the training loss", MAIN, FILL_MAIN, "render.png")
ev = box(12.25, 5.85, 3.6, 1.6, "05 Held-out evaluation", "31 held-out frames, all episodes\nPSNR / SSIM / LPIPS outside the arm", MAIN, FILL_MAIN, None)
nv = box(12.25, yT, 3.6, 1.65, "06 Novel views", "25 references × 4 camera moves", MAIN, FILL_MAIN, "novel_strip.png", thumb_h=0.62)

mid = yT + hT / 2
arrow((2.6, mid), (3.0, mid), MAIN)
arrow((5.45, mid), (5.85, mid), MAIN)
arrow((8.7, mid), (9.1, mid), MAIN)
arrow((11.85, mid + 0.6), (12.25, 6.65), MAIN)
arrow((11.85, mid - 0.6), (12.25, yT + 0.8), MAIN)

# ---- arm masks (bottom-left) ----
masks = box(3.0, 0.35, 2.45, 3.2, "02 Arm masks (SAM2)", "clicks on 1 frame,\ntracked through the\nwhole video", MASK, FILL_MASK, "masks.png", thumb_h=1.35)
arrow((4.95, 3.55), (6.6, yT), MASK, dashed=True, label="no features\non the arm", label_xy=(6.15, 3.72), rad=-0.15)
arrow((5.2, 3.0), (9.8, yT), MASK, dashed=True, label="excluded from loss", label_xy=(8.6, 3.55), rad=-0.1)
arrow((5.45, 2.2), (13.2, 5.85), MASK, dashed=True, label="excluded from metrics", label_xy=(11.2, 3.2), rad=0.12)

# ---- comparison baselines (bottom-right, light) ----
wg = box(8.15, 0.35, 2.9, 2.75, "wild-gaussians (comparison)", "same poses, no masks:\nlearns which pixels\nare transient", LIGHT, FILL_LIGHT, "wildgs.png", thumb_h=1.2, dashed=True)
zn = box(12.25, 0.35, 3.6, 2.75, "ZeroNVS (comparison)", "diffusion model: 1 photo +\nrelative camera → imagined view\n(same references and cameras)", LIGHT, FILL_LIGHT, "zeronvs.png", thumb_h=1.2, dashed=True)
arrow((7.3, yT), (9.0, 3.1), LIGHT, dashed=True, rad=0.15)
arrow((11.05, 2.2), (12.6, 5.85), LIGHT, dashed=True, rad=-0.25)
arrow((14.05, yT), (14.05, 3.1), LIGHT, dashed=True)

# ---- legend ----
ax.text(0.2, 3.25, "Legend", fontsize=9, weight="bold", color="#333")
for i, (c, ls, t) in enumerate([(MAIN, "-", "our pipeline"), (MASK, "--", "arm masks"), (LIGHT, "--", "comparison methods")]):
    y = 2.85 - 0.38 * i
    ax.plot([0.25, 0.75], [y, y], color=c, ls=ls, lw=2)
    ax.text(0.9, y, t, fontsize=8.6, va="center", color="#333")

fig.savefig(FIG / "fig_pipeline.pdf", bbox_inches="tight")
fig.savefig(FIG / "fig_pipeline.png", dpi=170, bbox_inches="tight")
print("wrote", FIG / "fig_pipeline.pdf", "and .png")
