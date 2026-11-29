---
title: "Novel View Synthesis of a Robot Manipulation Scene"
author: "Danny Youstra"
date: "December 2026"
bibliography: references.bib
---

<!--
HOW TO USE THIS SKELETON
- Everything inside <!-- ... --> comments is a study guide for you, not report text. It's
  invisible when rendered and dropped by pandoc. Delete the comments as you write each section.
- Each section's comment has:
    GOAL      what the section must accomplish for the reader
    KEY IDEAS the concepts, explained plainly — make sure you understand these first
    FACTS     exact numbers (from JOINT_SFM_AND_DELIVERABLES_SPEC.md; already checked)
    CHECK     questions you should be able to answer before writing (and in a meeting)
- Write prose in your own words. Tables are pre-filled; verify against the CSVs in figures/.
- Rubric mapping (from Task_Novel_View_Synthesis.md): (a) = §2, (b) = §3, (c) = §4, (d) = §5.
  Keep those labels visible in headings so the reader can check them off.
- Length target: ~6–8 pages + appendix of all 25×4 novel views.
- Write the Abstract LAST.
- Citations: [@key]; add entries to references.bib (list of keys at the bottom of this file).
- Convert later: pandoc report.md --citeproc -o report.pdf   (or -o report.tex for Overleaf)
-->

# Abstract

<!--
GOAL: 4–6 sentences. Problem → what makes this video hard → what you did → headline results.
Write last. Suggested beats:
 1. Task: novel views of a robot manipulation scene from one video.
 2. The video is a montage of 9 robot episodes with a robot-mounted camera that only pushes
    toward the table; the arm is the only moving object.
 3. Pipeline: SAM2 arm masks + COLMAP 4 SfM (exhaustive matching, global mapper) + 3D Gaussian
    Splatting with the arm excluded from the loss.
 4. Results: all 250 frames registered (vs 140 in a first attempt); 31.1 dB masked PSNR on 31
    held-out frames; arm cleanly removed; 25×4 novel views.
 5. Analysis: comparisons to wild-gaussians and ZeroNVS, and failure modes tied to the capture's
    forward-only viewpoint coverage.
-->

# 1. Introduction

<!--
GOAL: Set up the problem and why this particular video is harder than a standard NVS capture.
End with a short bullet list of what you did / found (a "contributions" list).

KEY IDEAS
- Novel view synthesis (NVS): render a scene from camera poses that weren't in the input.
  Two families (task doc): reconstruction-based (estimate camera poses with SfM, fit a 3D
  representation like NeRF / 3D Gaussians, render it) and generative (a diffusion model
  imagines the new view from one or a few images).
- Standard NVS captures walk *around* a static object. This video breaks three assumptions:
  1) It's a montage: 9 robot episodes spliced with hard cuts (no continuity between them).
  2) The camera is on the robot's body and mostly drives *straight toward* the table — little
     sideways motion ("baseline"), which is what both SfM and novel views depend on.
  3) The robot arm moves through the scene in most frames; everything else is static
     (you verified: goblet is reached for/nudged but never moves; bottle never moves).
- Interpretation of the target: the example outputs show the static scene without the robot,
  so the goal is novel views of the scene with the arm removed. (Mention this is an
  interpretation — and that the literal task says "images of the robot"; you come back to
  this in §5/§6.)

FACTS
- Video: 7,119 frames, 30 fps (237 s), 480×480.
- 9 episodes; hard cuts at ≈36.1, 70.1, 86.4, 96.9, 106.0, 128.5, 136.3, 151.9 s
  (ffmpeg scene detection, confirmed by watching).

CHECK
- Why does "the camera mostly moves forward" make reconstruction hard? (hint: triangulation
  needs rays from different directions; see §2.4)
- Why remove the arm rather than reconstruct it? What would reconstructing it require?
-->

![First frame of each of the 9 episodes. Each episode starts from a different far position
and drives toward the table; hard cuts separate them.](figures/fig_episodes.png)

<!-- Contributions bullets go here, e.g.:
- An analysis of the input showing it is a 9-episode montage with forward-only motion, and how
  this breaks a standard SfM pipeline (and how to fix it).
- A masked 3DGS pipeline that removes the arm and reconstructs all 250 frames.
- An evaluation protocol that doesn't penalize removing the arm (masked metrics, shared
  held-out set), and comparisons to wild-gaussians and ZeroNVS.
- A failure analysis tying novel-view artifacts to viewpoint coverage.
-->

# 2. Approach (a)

<!--
GOAL: Explain the pipeline so someone could re-implement it. One figure (pipeline diagram),
then one short subsection per stage. Describe the FINAL pipeline here; the debugging history
(June baseline, 8° test, GLOMAP) belongs in §3.1 / §4.1, not here.
Stage numbers match scripts/0N_*.py — mention the repo once.
-->

![Pipeline. Arm masks (dashed) are used in three places: SfM feature extraction, the 3DGS
training loss, and evaluation. Solid: our method; light: comparison baselines.
TODO: draw (TikZ or draw.io) — layout in the chat notes / TALKING_POINTS.](figures/fig_pipeline.png)

## 2.1 Frame selection and episode segmentation

<!--
KEY IDEAS
- Blurry frames produce bad feature matches. Score sharpness with the variance of the
  Laplacian (an edge-strength measure), keep the sharpest frame in each of 250 evenly spaced
  time bins → even coverage + no blur.
- Episode boundaries from ffmpeg scene-cut detection; each frame tagged with its episode
  (data/frames_manifest.csv). Used later to stratify held-out/reference frames.
FACTS
- Every 5th video frame scored; 250 frames kept (≈1 per second).
CHECK
- Why not just take every 28th frame?
- Why would denser sampling NOT fix the SfM problem? (closer frames = even less baseline)
-->

## 2.2 Arm masks with SAM2

<!--
KEY IDEAS
- SAM2 [@ravi2024sam2] is a promptable video segmentation model: click points on an object in
  one frame, it segments and tracks it through the video.
- One seed frame (85, arm large and clear), 10 positive clicks, propagated forward AND
  backward (a first version only tracked forward and missed earlier frames).
- Mask convention: white = keep, black = arm/ignore.
FACTS
- 250 masks; the arm covers up to ~20% of a frame in close-ups (e.g. 21% in frames 83/92).
CHECK
- Where are the masks used? (three places — see the pipeline figure)
-->

![Arm masks after undistortion, overlaid on held-out frames 83 and 92 (magenta = excluded).
The outline follows the gripper body and both fingers.](figures/fig_masks_undistorted.png)

## 2.3 Structure-from-Motion

<!--
GOAL: Final SfM setup + the one-paragraph intuition for why each choice was needed.

KEY IDEAS
- SfM [@schoenberger2016sfm] = (1) detect SIFT features per frame, (2) match features between
  frame pairs and verify with geometry, (3) "mapping": solve for all camera poses + sparse 3D
  points.
- Masks are given to feature extraction so no features lie on the arm (a moving object would
  produce matches that violate the static-scene assumption).
- Exhaustive matching (all 31k frame pairs) instead of sequential (each frame vs its ~10
  neighbors): sequential can't link across hard cuts; exhaustive finds that different
  episodes saw the same table.
- Global mapper (COLMAP 4.2.1's built-in GLOMAP [@pan2024glomap]): solves all rotations, then
  all positions at once — no fragile "initial pair" like incremental SfM.
- COLMAP 4.2.1 over 3.11: same features, but its verification keeps ~14% more pairs with full
  3D geometry, and all three 4.x mappers agree on focal length ≈505–523 px (3.11 models
  were far off: 353/308 and 714/525).
FACTS
- Features: CPU SIFT, mean 549 per frame, OPENCV camera model, single shared camera.
- Exhaustive: 13,643 verified pairs. Result: 250/250 frames in one model, 2,223 points,
  mean track length 28.3, reprojection error 0.74 px. Focal 517 / 510 px (≈50° FOV).
- All camera centers lie on a plane (3rd principal component = 0.4% of the 1st): consistent
  with a fixed-height camera on a wheeled robot — independent evidence the poses are right.
CHECK
- What is reprojection error, and why is "lowest reprojection error" not enough to pick a
  model? (§4.6: the 0.62 px model had a misplaced camera)
- Why does a global mapper avoid the "No good initial image pair" failure?
-->

![Final camera poses (top view left, side view right; arrows = viewing direction). Episodes
approach the table from different directions, which is what makes joint reconstruction
possible; all cameras lie on one plane (fixed-height robot camera).](figures/fig_cameras_final.png)

## 2.4 3D Gaussian Splatting with masked training

<!--
KEY IDEAS
- 3DGS [@kerbl2023gaussians]: the scene is ~0.5–1M colored, semi-transparent 3D Gaussians,
  initialized from the SfM points and optimized so rendered images match the training photos
  (loss = 0.8·L1 + 0.2·(1−SSIM)); densification adds/splits/prunes Gaussians.
  Implementation: gsplat [@ye2024gsplat] 1.5.3, 30k steps.
- Masked loss: before computing the loss, masked (arm) pixels of the render are replaced by
  the ground-truth pixels → zero error and zero gradient there, for both L1 and SSIM. So the
  model is never asked to explain the arm.
- Why not mask by just multiplying the loss? SSIM is computed over windows and returns one
  number per image, so you can't mask it per pixel after the fact.
- Gotcha worth one sentence: gsplat undistorts images before training; masks must go through
  the same undistortion (nearest-neighbor) or they'd be misaligned at the edges.
- Without masks (first attempt), the moving arm becomes a white haze (figure).
FACTS
- 219 training / 31 held-out frames; ~6 min training on an RTX 3080 Ti; ~620k Gaussians.
CHECK
- Why does a moving object turn into "haze" in an unmasked 3DGS model?
- Masking removes the arm — what can it NOT do? (§4.3: regions the arm always covered)
-->

![Without loss masks (first attempt), the moving arm is averaged into a white haze. Left: real
frame; right: render.](figures/fig_july_arm_haze.png)

## 2.5 Generating novel views

<!--
KEY IDEAS
- The task leaves "novel view" open; the example outputs are modest moves from a real camera,
  re-aimed at the same content. So: for each of 25 reference frames, (1) find a look-at point
  = the median depth of the SfM points that camera sees, along its viewing direction,
  (2) move the camera by offsets that are fractions of that distance (so moves are comparable
  for close-ups and far views), (3) turn it to look at the same point.
- Offsets (right, down, forward): (+0.08,0,0), (−0.08,0,0), (+0.15,0,0), (+0.05,0,+0.15).
  Forward is the best-supported direction because the robot itself drove forward.
- 25 references: ≥2 per episode, not held out, spread within episodes.
FACTS
- Large sideways moves (±0.30) were tried first and broke down → §4.2.
CHECK
- Why scale offsets by the look-at distance instead of using fixed distances?
- Why does a forward move render better than a sideways move for this capture?
-->

## 2.6 Evaluation protocol

<!--
KEY IDEAS
- Held-out frames: real photos excluded from training; rendering their poses and comparing
  to the photo measures novel-view quality where ground truth exists (the 25×4 novel views
  have no ground truth).
- Shared held-out set *by name*: 31 frames (~1 in 8, ≥1 per episode, never an episode's first
  frame) — identical across every compared run, so numbers are comparable.
- Masked metrics: PSNR / SSIM / LPIPS [@zhang2018lpips] computed only outside the arm mask.
  The real frames contain the arm; a method that correctly removes it would otherwise be
  penalized (~12 dB difference between full-image and masked PSNR).
- Caveat to state honestly: held-out frames lie along the robot's path between training
  frames → this measures interpolation, not large extrapolation.
CHECK
- What do PSNR, SSIM, LPIPS each measure? Which is perceptual? Is lower better for LPIPS?
- Why is the "common 17 frames" comparison needed for the June baseline?
-->

## 2.7 Comparison methods

<!--
KEY IDEAS
- wild-gaussians [@kulhanek2024wildgaussians] (via NerfBaselines [@kulhanek2024nerfbaselines]):
  3DGS designed for "in the wild" photo collections; learns per-pixel uncertainty to down-weight
  transient objects and per-image appearance. Trained with NO masks, same SfM and held-out
  frames → tests "explicit masks vs. a model that handles transients itself".
- ZeroNVS [@sargent2024zeronvs]: a diffusion model (Zero-1-to-3 family [@liu2023zero123])
  conditioned on one image + a relative camera. The paper distills a NeRF per image (~3 h on
  an A100); we sample the diffusion model directly for each target view (seconds each) with
  the same references and target cameras as 3DGS. Scale term = 20th-percentile SfM depth.
  Views are independent samples (not 3D-consistent).
CHECK
- What's the fundamental difference between reconstruction and generation for NVS?
-->

# 3. Results (b)

## 3.1 Structure-from-Motion

<!--
GOAL: Show the before/after and why the final setup was chosen (short — details in §4.1).
FACTS: verified from outputs/sfm_stats_c4.csv and the spec's Phase 1 results.
-->

| SfM configuration | Frames registered (largest model) | Models | Reproj. error (px) | Focal fx / fy (px) |
|---|---|---|---|---|
| COLMAP 3.11, sequential + loop detection (first attempt) | 140 / 250 | 3 | 0.74 | 353 / 308 |
| COLMAP 3.11, exhaustive | 250 / 250 | 2 | 0.91 | 714 / 525 |
| COLMAP 4.2.1, exhaustive, incremental | 250 / 250 | 3 | 0.76 | 523 / 505 |
| **COLMAP 4.2.1, exhaustive, global (final)** | **250 / 250** | **1** | **0.74** | **517 / 510** |
| COLMAP 4.2.1, exhaustive, calibrator + global | 250 / 250 | 1 | 0.62 | 515 / 520 |

<!-- Note: first attempt registered only frames 108–249 (episodes 5–8). 4.2.1 rows are the
final scripted run (sfm/c4/*); the global mapper isn't fully deterministic, so a rerun gives
slightly different focal lengths (still ≈505–523). -->

## 3.2 Held-out evaluation

<!--
GOAL: The main quantitative table + one figure showing arm removal and filled-in occlusions.
KEY POINTS TO MAKE
- Final model: 31.1 dB masked PSNR over 31 held-out frames spanning all 9 episodes.
- On the 17 frames the first attempt also covers, the final SfM is modestly better
  (+0.3 dB PSNR, LPIPS 0.138 → 0.103) — the big win is coverage (whole video vs. half).
- The three COLMAP 4 models are within ~0.4 dB; global wins on all three masked metrics.
- Full-image PSNR (~19 dB) is shown for reference only (penalizes arm removal).
FACTS: figures/heldout_table_sfm.csv, figures/heldout_table_wildgs.csv
-->

| Method (masked metrics) | Frames | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Common-17 PSNR / SSIM / LPIPS | Full-image PSNR |
|---|---|---|---|---|---|---|
| 3DGS + masks, first-attempt SfM | 17 | 31.34 | 0.917 | 0.138 | 31.34 / 0.917 / 0.138 | 17.59 |
| 3DGS + masks, COLMAP 4 incremental | 31 | 30.82 | 0.926 | 0.125 | 31.78 / 0.930 / 0.111 | 18.77 |
| **3DGS + masks, COLMAP 4 global (final)** | **31** | **31.13** | **0.933** | **0.112** | 31.65 / **0.933 / 0.103** | **19.02** |
| 3DGS + masks, COLMAP 4 calibrator + global | 31 | 30.76 | 0.919 | 0.133 | 31.83 / 0.932 / 0.106 | 18.58 |
| wild-gaussians (no masks) | 31 | 27.16 | 0.898 | 0.150 | 27.97 / 0.900 / 0.134 | 18.44 |

![Held-out frames from episodes 1–3 (masked PSNR under each). The arm is removed and the
table/bottle it occluded are filled in from other views; the first-attempt SfM never
registered these frames.](figures/fig_heldout_ep1-3.png)

## 3.3 Novel views

<!--
GOAL: Show the deliverable (25 references × 4 views). Main text: one sheet; appendix: all.
KEY POINTS
- Small sideways and forward moves are clean, especially in episodes 0–1.
- Quality degrades with sideways distance and in close-up episodes (§4.2–4.3).
-->

![Novel views for 5 of the 25 references (all 25 in the appendix). Columns: real reference,
then right 0.08, left 0.08, right 0.15, forward 0.15 + right 0.05 (fractions of the
look-at distance).](figures/fig_novel_deliverable_00.png)

## 3.4 Masks vs. learned transients (wild-gaussians)

<!--
KEY POINTS
- Masks win by ~4 dB masked PSNR (31.1 vs 27.2).
- wild-gaussians also removes the arm, but leaves faint haze where the arm usually is and a
  doubled/ghosted goblet — the object the gripper keeps reaching for looks partly transient.
- Trade-off: masks need human annotation (SAM2 clicks); a learned model needs none but can't
  know *which* object is transient.
FACTS: wild-gaussians 70k steps (~56 min), NerfBaselines default protocol (no test-time
appearance fitting); its masks were undistorted with NerfBaselines' own warp (verified exact).
-->

![Held-out comparison: first attempt (not registered), final 3DGS + masks, wild-gaussians.
Note the haze and the ghosted goblet in wild-gaussians.](figures/fig_wildgs_vs_masks.png)

## 3.5 Reconstruction vs. generation (ZeroNVS)

<!--
KEY POINTS (opposite failure modes)
- 3DGS: faithful where observed, removes the arm, but smears off the robot's path.
- ZeroNVS: always clean-looking, never smears; but keeps the arm (it's in the input image —
  it renders *the robot* from the new viewpoint), invents details (ref 110's bottle becomes a
  crumpled shape), often moves the camera less than requested, and views aren't consistent
  with each other.
- Full ZeroNVS (score distillation into one NeRF) is designed to combine the two.
- Forward views look best for ZeroNVS partly because zooming in reveals little new content.
-->

![Same references and target cameras: 3DGS vs. ZeroNVS (direct diffusion sampling).](figures/fig_3dgs_vs_zeronvs.png)

# 4. Failure cases (c)

<!--
GOAL: Each failure = what you see + why it happens + evidence (ideally a test you ran).
This is the section where you show research judgment — the "why" and the tests matter more
than the failure itself.
-->

## 4.1 SfM fragmentation (first attempt)

<!--
WHAT: COLMAP 3.11 with sequential matching registered 140/250 frames, split into 3 models;
episodes 0–1 (frames 0–70) never registered.
WHY: hard cuts break sequential matching; forward-only motion over a near-planar table means
most frame pairs are classified "planar or panoramic" (no usable depth) → COLMAP's incremental
mapper can't find a starting pair with ≥16° triangulation angle ("No good initial image pair").
TESTS (one variable at a time, on the same database):
- lowering the start angle to 8°: 141 → 2 frames (worse — accepts a weak starting pair);
- relaxing the forward-motion limit: no change (ruled out);
- exhaustive matching on a clean database: 250/250. An earlier exhaustive run had collapsed to
  2 frames, initially blamed on repetitive texture; the evidence points to stale matches in a
  reused database instead.
CHECK: what is "triangulation angle" and why does incremental SfM need a good starting pair?
-->

## 4.2 Off-path novel views and "billboard" floaters

<!--
WHAT: sideways moves produce smears; ±0.30 broke down almost everywhere. In the distance sweep
(right 0.05 → 0.20), some references are WORSE at small offsets than large ones.
TEST: rendering the exact reference pose is clean, and a forward move is clean, but a 0.05
sideways move shows a large smear. Rejected hypothesis: floaters hidden inside the arm mask
(the exact-pose render is clean in the arm region).
WHY (interpretation): with few frames per episode, all moving forward, 3DGS can explain each
training view with Gaussians near the camera that only line up from that line of sight
(overfitting in 3D). Held-out frames lie on the same line of sight, so held-out metrics don't
detect it.
-->

![Distance sweep (right 0.05 → 0.20): smears at small offsets that clear at larger ones.](figures/fig_sweep_billboards.png)

![Same references at the exact pose, right 0.05, back 0.05, forward 0.05: clean at the exact
pose and moving forward, smeared after a small sideways move.](figures/fig_billboard_test.png)

## 4.3 Regions the arm always hid

<!--
WHAT: in episode-8 close-ups, a dark region appears on the left after a small sideways move.
WHY: the arm occupies that part of the frame in every close-up, so the floor behind it was
never observed by any training camera. Masking removes the arm but can't create content that
was never seen. (This is exactly what generative priors like ZeroNVS are for.)
FIGURE: fig_novel_deliverable_04.png, view1 column (or crop it).
-->

## 4.4 Far "start of episode" views

<!--
WHAT: the first frame of each episode (far view) renders with heavy floaters (11.9–13.4 dB in
an earlier unmasked test), even though the layout is right.
WHY: each episode spends ~1–2 s far from the table → few training views there; floaters
placed for the close-up views sit in the far views' line of sight.
NOTE: the shared held-out set deliberately excludes episode first frames (they're scarce
training data) → the 31.1 dB average doesn't include this weakness; say so.
-->

![Earlier test (no masks, every-8th split): close views render well; far episode-start views
fill with floaters even though the table/floor layout is correct.](figures/fig_far_view_floaters.png)

## 4.5 Auto-exposure

<!--
WHAT: frame 75 scores 19.1 dB yet looks correct.
TEST: render is uniformly ~10% darker in all channels (brightness, not color), sub-pixel
shift (pose fine). Removing the per-image brightness offset: 19.1 → 27.4 dB. Across 31
frames, only 2 frames shift >3% (75 and 117), but per-image brightness correction lifts the
average 31.1 → 32.8 dB (upper bound — uses ground truth).
WHY: the robot camera's auto-exposure changes between frames; 3DGS learns one color per
Gaussian. Fix: per-image appearance models (wild-gaussians has them; gsplat has app_opt /
bilateral grid).
-->

![Frame 75: real, render, |error| ×4. The error is a uniform brightness offset, not geometry.](figures/fig_exposure_frame75.png)

## 4.6 Lowest reprojection error ≠ best reconstruction

<!--
WHAT: the calibrator + global SfM had the lowest reprojection error (0.62 px) but one camera
(frame 154) placed ~25× too far from the scene center (43 vs a median of 1.8). That inflated
gsplat's scene-scale parameter ~9×, loosening densification thresholds for the whole model;
it scored worst of the COLMAP 4 models on all 31 frames.
LESSON: reprojection error averages over points; one misplaced camera barely moves it. Check
camera geometry, and pick SfM models by downstream quality.
-->

# 5. Limitations and how to address them (d)

<!--
GOAL: For each limitation: what it is → which failure case it causes → concrete fix (with a
citation where possible). Keep it crisp; 1 paragraph or a table.

1. Narrow, forward-only viewpoint coverage (→ §4.2, §4.4)
   Fixes: depth priors from monocular depth networks; opacity/scale regularization against
   floaters; sparse-view 3DGS methods (FSGS [@zhu2024fsgs], DNGaussian [@li2024dngaussian]);
   denser sampling of the scarce far/approach frames.
2. Unobserved regions behind the arm (→ §4.3)
   Fix: generative priors to fill in plausibly — e.g. full ZeroNVS (score distillation) or
   diffusion-based inpainting of the 3DGS renders.
3. Human annotation for masks (→ §3.4)
   Trade-off with learned transients (wild-gaussians); could combine (masks for the arm,
   uncertainty for the rest).
4. Exposure variation (→ §4.5)
   Per-image appearance embeddings / bilateral grids.
5. Evaluation measures interpolation (→ §2.6)
   Held-out frames lie on the robot's path; extrapolation is only judged qualitatively.
6. The robot itself is removed, not rendered.
   The literal task asks for "images of the robot"; rendering the arm from new views needs a
   dynamic/articulated model (e.g. Gaussians driven by the robot's joint states) — a natural
   follow-up.
-->

# 6. Conclusion

<!--
3–5 sentences: what worked (masked 3DGS on a jointly reconstructed montage), what the main
limitation is (coverage), and one forward-looking sentence (articulated robot reconstruction /
generative priors).
-->

# Appendix A. All novel views (25 references × 4)

![References 1–5](figures/fig_novel_deliverable_00.png)

![References 6–10](figures/fig_novel_deliverable_01.png)

![References 11–15](figures/fig_novel_deliverable_02.png)

![References 16–20](figures/fig_novel_deliverable_03.png)

![References 21–25](figures/fig_novel_deliverable_04.png)

# Appendix B. Reproducibility

<!--
Short: repo URL, README, hardware (RTX 3080 Ti, 12 GB), stage runtimes, environments
(nvs: gsplat 1.5.3 / CUDA 13; colmap4: COLMAP 4.2.1; nb: NerfBaselines 1.2.12; zeronvs:
torch 2.0.1+cu118). Runtimes: SfM ~5.5 min (CPU), gsplat ~6 min, wild-gaussians ~56 min,
ZeroNVS sampling a few seconds per reference (all 25 refs in a few minutes).
-->

# References

<!--
references.bib keys used above (add BibTeX entries; titles/venues listed so you can find them):
- schoenberger2016sfm   Schönberger & Frahm, "Structure-from-Motion Revisited", CVPR 2016
- pan2024glomap         Pan et al., "Global Structure-from-Motion Revisited", ECCV 2024
- ravi2024sam2          Ravi et al., "SAM 2: Segment Anything in Images and Videos", 2024
- kerbl2023gaussians    Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field
                        Rendering", SIGGRAPH 2023 (ACM TOG)
- ye2024gsplat          Ye et al., "gsplat: An Open-Source Library for Gaussian Splatting", 2024
- mildenhall2020nerf    Mildenhall et al., "NeRF", ECCV 2020 (cite in the intro)
- kulhanek2024wildgaussians  Kulhanek et al., "WildGaussians: 3D Gaussian Splatting in the
                        Wild", NeurIPS 2024
- kulhanek2024nerfbaselines  Kulhanek & Sattler, "NerfBaselines", 2024
- sargent2024zeronvs    Sargent et al., "ZeroNVS: Zero-Shot 360-Degree View Synthesis from a
                        Single Image", CVPR 2024
- liu2023zero123        Liu et al., "Zero-1-to-3: Zero-shot One Image to 3D Object", ICCV 2023
- zhang2018lpips        Zhang et al., "The Unreasonable Effectiveness of Deep Features as a
                        Perceptual Metric", CVPR 2018
- zhu2024fsgs           Zhu et al., "FSGS: Real-Time Few-shot View Synthesis using Gaussian
                        Splatting", ECCV 2024
- li2024dngaussian      Li et al., "DNGaussian: Optimizing Sparse-View 3D Gaussian Radiance
                        Fields with Global-Local Depth Normalization", CVPR 2024
Verify each entry's details from the paper's page before submitting.
-->
