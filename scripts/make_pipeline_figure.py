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

fig, ax = plt.subplots(figsize=(16, 5.6))
ax.set_xlim(0, 16)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(x, y, w, h, title, body, color, fill, thumb=None, thumb_h=1.25, dashed=False, body_color="#333", extra=None):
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
    ax.text(x + w / 2, top - 0.02, title, ha="center", va="top", fontsize=10, weight="bold", color=color)
    t = ax.text(x + w / 2, top - 0.3, body, ha="center", va="top", fontsize=8.4, color=body_color, linespacing=1.3)
    if extra:  # (text, color) line under the body
        n = body.count("\n") + 1
        ax.text(x + w / 2, top - 0.3 - 0.215 * n, extra[0], ha="center", va="top", fontsize=8.4, color=extra[1])


def arrow(p, q, color, dashed=False, rad=0.0, lw=1.6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
                                 ls=(0, (4, 3)) if dashed else "-", connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2, zorder=2))


def label(x, y, text, color):
    ax.text(x, y, text, fontsize=8, color=color, ha="center", va="center", style="italic",
            bbox=dict(fc="white", ec="none", pad=0.5), zorder=4)


# ---- main pipeline (top row) ----
yT, hT = 2.9, 2.6
box(0.15, yT, 2.35, hT, "Input video", "237 s, 30 fps, 480×480\n9 robot episodes (hard cuts)", MAIN, FILL_MAIN, "video.png")
box(2.85, yT, 2.35, hT, "01 Frame selection", "sharpest frame per\ntime bin → 250 frames\n(≈1 per second)\n\nepisode labels from\ncut detection", MAIN, FILL_MAIN)
box(5.55, yT, 2.85, hT, "03 Camera poses (SfM)", "COLMAP 4.2.1: SIFT →\nexhaustive matching → global\nmapper → all 250 poses", MAIN, FILL_MAIN, "sfm.png")
box(8.75, yT, 2.85, hT, "04 3D Gaussian Splatting", "gsplat, 30k steps; arm pixels\nexcluded from the loss", MAIN, FILL_MAIN, "render.png")
hE = 1.2
box(11.95, yT + hT - hE, 3.9, hE, "05 Held-out evaluation", "31 held-out frames, all 9 episodes\nPSNR / SSIM / LPIPS",
    MAIN, FILL_MAIN, extra=("computed outside the arm masks", MASK))
box(11.95, yT, 3.9, hT - hE - 0.15, "06 Novel views", "25 references × 4 camera moves", MAIN, FILL_MAIN, "novel_strip.png", thumb_h=0.45)

mid = yT + hT / 2
for x0, x1 in [(2.5, 2.85), (5.2, 5.55), (8.4, 8.75)]:
    arrow((x0, mid), (x1, mid), MAIN)
arrow((11.6, mid + 0.45), (11.95, yT + hT - hE / 2), MAIN)
arrow((11.6, mid - 0.45), (11.95, yT + 0.7), MAIN)

# ---- arm masks (bottom-left) and where they're used ----
box(2.85, 0.15, 2.35, 2.45, "02 Arm masks (SAM2)", "clicks on 1 frame,\ntracked through the video", MASK, FILL_MASK, "masks.png", thumb_h=1.15)
arrow((5.2, 2.2), (6.4, yT), MASK, dashed=True, rad=0.2)
label(5.95, 2.4, "no SfM features\non the arm", MASK)
arrow((5.2, 1.55), (9.6, yT), MASK, dashed=True, rad=0.15)
label(8.05, 2.0, "excluded from\nthe training loss", MASK)

# ---- comparison methods (bottom-right, light) ----
box(8.75, 0.15, 2.85, 2.35, "wild-gaussians (baseline)", "same poses, no masks: learns\nwhich pixels are transient;\nscored with the same evaluation",
    LIGHT, FILL_LIGHT, "wildgs.png", thumb_h=1.05, dashed=True)
box(11.95, 0.15, 3.9, 2.35, "ZeroNVS (baseline)", "diffusion model: 1 photo + relative camera\n→ imagined view (same refs and cameras)",
    LIGHT, FILL_LIGHT, "zeronvs.png", thumb_h=1.05, dashed=True)
arrow((8.1, yT), (9.3, 2.5), LIGHT, dashed=True, rad=0.2)
arrow((13.9, yT), (13.9, 2.5), LIGHT, dashed=True)

# ---- legend ----
ax.text(0.2, 2.4, "Legend", fontsize=9, weight="bold", color="#333")
for i, (c, ls, t) in enumerate([(MAIN, "-", "our pipeline"), (MASK, "--", "arm masks"), (LIGHT, "--", "comparison baselines")]):
    y = 2.0 - 0.36 * i
    ax.plot([0.25, 0.75], [y, y], color=c, ls=ls, lw=2)
    ax.text(0.9, y, t, fontsize=8.4, va="center", color="#333")

fig.savefig(FIG / "fig_pipeline.pdf", bbox_inches="tight")
fig.savefig(FIG / "fig_pipeline.png", dpi=170, bbox_inches="tight")
print("wrote", FIG / "fig_pipeline.pdf", "and .png")
