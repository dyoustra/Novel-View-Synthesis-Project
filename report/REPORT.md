---
title: "Novel View Synthesis of a Robot Manipulation Scene"
author: "Danny Youstra"
date: "December 2026"
bibliography: references.bib
---

<!--
HOW TO USE THIS SKELETON
- The HTML comments in this file are a study guide for you, not report text: invisible when
  rendered and dropped by pandoc. Delete each one as you write its section.
- Each comment has:
    GOAL      what the section must do for the reader
    KEY IDEAS the concepts, explained plainly; understand these first
    FACTS     exact numbers (from JOINT_SFM_AND_DELIVERABLES_SPEC.md; verified)
    CHECK     questions you should be able to answer before writing (and in the meeting)
- Target: ~4-5 pages + appendix. The assignment asks for exactly (a) approach, (b) results on
  >=25 images x 4 novel views, (c) failure cases, (d) limitations + fixes. Headings carry those
  letters so the reader can check them off. The overview is one paragraph; the conclusion is
  2-3 sentences.
- Depth that doesn't fit lives in the repo (report/TALKING_POINTS.md, the spec) and in the
  meeting. Short report + "I can tell you more" beats a long report.
- Suggested writing order: (a) -> (b) -> (c) -> (d) -> overview -> conclusion.
- Citations: [@key], keys listed at the bottom. Convert at the end:
    pandoc report.md --citeproc -o report.pdf      (or -o report.tex for Overleaf)
-->

# Overview

<!--
GOAL: ONE paragraph (replaces abstract + introduction). Beats:
 1. Task: render a robot manipulation scene from camera positions not in the input video.
 2. The three facts about the video that drive every design choice:
    - it's a montage of 9 robot episodes joined by hard cuts;
    - the camera is on the robot's body and mostly drives straight toward the table
      (little sideways motion);
    - only the robot arm moves (you verified: goblet reached for/nudged, never moves; bottle
      never moves).
 3. Interpretation: the example outputs show the static scene without the robot, so the goal
    is novel views of the scene with the arm removed.
 4. One sentence on the approach + headline results: all 250 frames reconstructed (vs 140
    in a first attempt), arm cleanly removed, 31.1 dB masked PSNR on 31 held-out frames,
    25 x 4 novel views.

KEY IDEAS
- Novel view synthesis (NVS): render a scene from camera poses that weren't captured.
  Reconstruction-based: estimate camera poses (SfM), fit a 3D representation (NeRF
  [@mildenhall2020nerf] / 3D Gaussians), render it. Generative: a diffusion model imagines
  the new view from one image.
- Standard NVS captures walk AROUND a static scene. This one drives TOWARD it, in 9
  disconnected pieces, with a moving arm in front. Each of these breaks a default assumption.
FACTS
- Video: 7,119 frames, 30 fps (237 s), 480x480; hard cuts at ~36, 70, 86, 97, 106, 129,
  136, 152 s.
CHECK
- Why does "drives straight toward the table" make reconstruction hard? (triangulation needs
  views from different directions)
- Why remove the arm instead of reconstructing it?
-->

Given a ~4 minute video of a robot arm moving and manipulating objects on a table, I worked to render new scene images from camera viewpoints not originally portrayed in the source content. My Novel View Synthesis (NVS) pipeline first estimated camera poses from the source content, fitted a 3D scene representation, applied slight offsets to the estimated camera positions of certain frames, and rendered the scene from that perspective.

The source video is a montage of 9 distinct episode with hard cuts. The camera position relative to the robot arm remains constant, as it is mounted directly behind the arm in every episode. Each episode mostly contains some forward motion to start, some slight sideways motion and/or rotation, and ends with arm manipulation. Although the arm occasionally touches the goblet/bottle on the table, they are never significantly moved, meaning we didn't have to mask those objects out of the 3D representation.

![First frame of each of the 9 episodes: each starts at a different distance and direction,
then drives toward the table.](figures/fig_episodes.png)

# Approach

<!--
GOAL: describe the FINAL pipeline so someone could re-implement it: one figure, one short
paragraph per stage. The debugging history (first attempt, 8-degree test, GLOMAP) goes in (c),
not here. Stage numbers match scripts/0N_*.py; mention the repo once.
-->

The task spec presented two different recommended directions, and I was curious to explore both paths and see how they both performed on this example. As such, the pipeline splits halfway through depending on whether you'd like to use traditional the 3D gaussian space representaion method or diffusion-based ZeroNVS to generate your novel views.

The source video is first broken down via ffmpeg into clear discrete frames, around one per second. Then I chose a seed frame where the entire robot arm and hand was large, in frame, and clearly visible. Then, by manually marking coordinates `12,270 50,230 100,160 171,153 195,196 212,191 222,182 229,236 263,330 324,281`, I handed off the single-frame mask to Meta's video segmentation model SAM2. It segmented the object bounded by my coordinates and tracked it across the rest of the frames (in both directions from the seed frame `85`).
![Seed coordinates for arm mask](figures/fig_sam2_clicks.png)

We then use this mask in two steps: first, by excluding the arm from the next Structure from Motion (SfM) step, where 3D camera poses are derived from the video frames by identifying and matching common features across multiple overlapping 2D images. The arm is excluded from these features. I decided to exhaustively match every pair of frames to find better links across hard cuts between episodes, as similar positions sometimes showed up at far-apart timestamps in the source video. The global mapper, built into COLMAP 4.2.1 as GLOMAP then solves all rotations, then (X,Y,Z) positions, at once. This prevented a dependency on a "good" starting pair of frames. SfM coordinates are then combined with (R,G,B) pixel data to dorm dense 3D color point clouds.

Second, the mask then excludes the only (significantly) moving object throughout the entire video from 3D Gaussian Splatting (3DGS) via `gsplat`, giving us the shape and orientation of our scene. I held out 31 frames across all 9 episodes from the training set for later comparison. My initial attempt to run `gsplat` without an arm mask resulted in a white haze (Appendix C). Out of my own interest, I decided to also try the `wild-gaussians` framework, which takes the raw SfM camera poses without the SAM2 arm mask, automatically learning which pixels are transient.

From there, it's just a matter of rendering views from different coordinats than those provided by the SfM source frames. I compared the synthesized view output with 3 separate metrics: PSNR, SSIM, and LPIPS, out of curiosity how neural network activation difference might differ from raw pixel difference. The masked arm pixels are directly inserted into the render to prevent error from the masked out arm.

![Pipeline. Arm masks (dashed) are used in three places: SfM feature extraction, the 3DGS
training loss, and evaluation. Bold: our method; light: comparison baselines.
TODO: draw (TikZ or draw.io).](figures/fig_pipeline.png)

## Camera poses (Structure-from-Motion) DONE

<!--
KEY IDEAS
- CPU SIFT, ~549 features per frame; 13,643 verified frame pairs.
- Result: all 250 frames in one model, 2,223 3D points, reprojection error 0.74 px,
  focal length 517/510 px (~50 degree field of view).
- All cameras lie on one plane (3rd principal component = 0.4% of the 1st), as they must for
  a fixed-height camera on a wheeled robot: evidence the poses are right that doesn't depend
  on any metric we chose.
-->

## 3D Gaussian Splatting with a masked loss DONE

<!--
FACTS
- 219 training / 31 held-out frames; ~6 min on an RTX 3080 Ti; ~620k Gaussians.
-->

## Novel views

<!--
KEY IDEAS
- The example outputs are modest moves from a real camera, re-aimed at the same content. So,
  for each of 25 reference frames: (1) look-at point = median depth of the 3D points that
  camera sees, along its viewing direction; (2) move the camera by fractions of that distance
  (comparable for close-ups and far views); (3) re-aim it at the look-at point.
- 4 views: right 0.08, left 0.08, right 0.15, forward 0.15 (+ right 0.05). Forward is the
  best-supported direction because the robot itself drove forward.
- 25 references: >=2 per episode, none held out.
-->

## Evaluation and comparison methods

<!--
KEY IDEAS
- Held-out frames: real photos excluded from training. Rendering their poses and comparing
  to the photo measures novel-view quality where ground truth exists (the 25 x 4 novel views
  have none).
- The same 31 held-out frames (by name) for every compared run, >=1 per episode.
- Masked metrics: PSNR, SSIM, and LPIPS [@zhang2018lpips] only outside the arm mask. The real
  frames contain the arm, so a method that correctly removes it would otherwise be penalized
  (~12 dB gap between full-image and masked PSNR).
- Honest caveat: held-out frames lie along the robot's path, so this measures interpolation,
  not large moves.
- Comparisons (same SfM, same held-out frames):
  - wild-gaussians [@kulhanek2024wildgaussians] via NerfBaselines [@kulhanek2024nerfbaselines]:
    3DGS for "in the wild" photos that learns to down-weight transient objects. Trained with NO
    masks: explicit masks vs. a model that handles transients itself.
  - ZeroNVS [@sargent2024zeronvs] (a Zero-1-to-3 [@liu2023zero123] style diffusion model):
    one image + relative camera -> imagined view. The paper distills a NeRF per image
    (~3 h on an A100); we sample the diffusion model directly for the same references and
    target cameras. Views are independent samples, not 3D-consistent.
CHECK
- What does each metric measure? Which one is perceptual? Is lower better for LPIPS?
- Reconstruction vs. generation: what's the fundamental difference?
-->

# Results

<!--
GOAL: one main table, the arm-removal figure, one novel-view sheet, and the two comparisons.
All 25 x 4 views go in Appendix A.
-->

![Final camera poses: top view (left) and side view (right); arrows show viewing direction.
Episodes approach the table from different directions, which is what makes joint
reconstruction possible. All cameras lie on one plane (fixed-height robot camera).](figures/fig_cameras_final.png)

<!--
MAIN TABLE: key points to make in prose
- Final: 31.1 dB masked PSNR over 31 held-out frames covering all 9 episodes.
- On the 17 frames the first attempt also covers, the final model is modestly better
  (+0.3 dB, LPIPS 0.138 -> 0.103). The big win is coverage: the whole video vs. half.
- Masks beat wild-gaussians by ~4 dB.
- Footnote: two other COLMAP 4 mapper variants scored within ~0.4 dB (30.8 and 30.8 dB).
FACTS: figures/heldout_table_sfm.csv, figures/heldout_table_wildgs.csv
-->
## Quantitive Comparison: `gsplat` 3DGS vs `wild-gaussians`

| Method (metrics outside the arm mask) | Held-out frames | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| **`gsplat` + arm masks** | **31** | **31.13** | **0.933** | **0.112** |
| `wild-gaussians`, no masks | 31 | 27.16 | 0.898 | 0.150 |

![Held-out frames from episodes 1-3, masked PSNR under each. The arm is removed and the table
and bottle it hid are filled in from other views; the first attempt never registered these
frames.](figures/fig_heldout_ep1-3.png)

![Novel views for 5 of the 25 references (all 25 in Appendix A). Columns: real reference, then
right 0.08, left 0.08, right 0.15, and forward 0.15 + right 0.05 (fractions of the look-at
distance).](figures/fig_novel_deliverable_00.png)

### Qualitative Comparisons
`wild-gaussians` does a good job of removing nearly the entire arm, but leaves a faint haze where the arm usually is and a much more hazy, transient, almost ghosted goblet. The lack of a precise, human-defined mask on which exact object is transient shows especially for non-transient objects overlapping with transient ones that should be masked by SAM2.

`ZeroNVS` looks like a diffusion model. It doesn't suffer from the same gaussian-induced smearing and the objects look well-defined given the quality, but inconsistent hallucinated details of the background floor, wall, lighting, and the objects on the table are much more common. It's more capable of large camera transformations from source frames without devolving into gaussian smears, but is more unfaithful to the original training views.

![wild-gaussians vs. masks on held-out frames: note the haze and the ghosted goblet.](figures/fig_wildgs_vs_masks.png)

![Same references and target cameras: 3DGS vs. ZeroNVS (direct diffusion sampling).](figures/fig_3dgs_vs_zeronvs.png)

# Failure cases

**SfM fragmentation (first attempt).**

I originally ran COLMAP 3.11 with sequential, *not* global, matching. It seemed the standard pipeline according to the repo's documentation. However, sequential matching only registered 140/250 frames, completely leaving out the first two episodes in frames 0-1. I was using a tool that I didn't fully understand, but that failure taught me about how the hard-cut episodic structure of the video content wasn't compatible with a sequential matching algorithm. Additionally, forward-only motion over a flat table didn't carry much depth information for those initial frames. I was forced to look more deeply into how COLMAP works, conceptually, after which I toyed around with some run options like the triangulation angle before realizing that an exhaustive matching would register all 250 frames.

**Off-path views and smearing**

When creating novel views for this report, I first tried some greater offsets from the SfM-known camera poses. I noticed that, especially for large horizontal camera translations, the render would look terrible with a lot of smearing. At first, I thought it likely had to do with issues in my arm mask, as there was a good amount of white smear being rendered. I now believe that the small frame sample size per episode, combined with repetitive small forward movement, caused the 3D gaussians to overfit that specific camera path. Sideways translations miss that line of sight.

![Same references at the exact pose, right 0.05, back 0.05, and forward 0.05: clean at the
exact pose and moving forward, smeared after a small sideways move.](figures/fig_billboard_test.png)

# Limitations

One key limitation was the fact that nearly all of the movement in the source video was forward view movement. Because there's not much more marginal information gained by a camera move forward from the previous frame, I found that a lot of the valuable SfM information came from episode changes rather than forward movement or arm manipulation. (how to address?)

The arm never truly picked up and moved the bottle or the goblet, but it did nudge both of them and modify their position and rotation for a few frames at a time. This fuzzed the 3D position of these objects slightly. This could be addressed by manually excluding these manipulation frames from SfM feature extraction.

We can't see the robot, as it's fully masked away! (how to address)

# Conclusion

<!-- 2-3 sentences: masked 3DGS on a jointly reconstructed montage works and removes the arm;
the main limitation is viewpoint coverage; one forward-looking sentence (generative priors /
articulated robot reconstruction). -->

# Appendix A. All novel views (25 references x 4)

![References 1-5](figures/fig_novel_deliverable_00.png)

![References 6-10](figures/fig_novel_deliverable_01.png)

![References 11-15](figures/fig_novel_deliverable_02.png)

![References 16-20](figures/fig_novel_deliverable_03.png)

![References 21-25](figures/fig_novel_deliverable_04.png)

# Appendix B. Reproducibility

<!--
A few lines: repo URL + README; hardware (RTX 3080 Ti, 12 GB); environments (nvs: gsplat 1.5.3;
colmap4: COLMAP 4.2.1; nb: NerfBaselines 1.2.12; zeronvs: torch 2.0.1+cu118); runtimes (SfM
~5.5 min on CPU, gsplat ~6 min, wild-gaussians ~56 min, ZeroNVS a few seconds per reference).
-->

# Appendix C. Additional failure figures

![First attempt without loss masks: the moving arm is averaged into a white haze (left: real,
right: render).](figures/fig_july_arm_haze.png)

![Distance sweep (right 0.05 -> 0.20): smears at small offsets that clear at larger ones.](figures/fig_sweep_billboards.png)

![Earlier unmasked test: close views render well; far episode-start views fill with floaters,
though the table and floor layout is correct.](figures/fig_far_view_floaters.png)

![Frame 75: real, render, |error| x4. The error is a uniform brightness offset, not geometry.](figures/fig_exposure_frame75.png)

# References

<!--
references.bib keys used above (add BibTeX entries; verify details on each paper's page):
- mildenhall2020nerf    Mildenhall et al., "NeRF", ECCV 2020
- schoenberger2016sfm   Schonberger & Frahm, "Structure-from-Motion Revisited", CVPR 2016
- pan2024glomap         Pan et al., "Global Structure-from-Motion Revisited", ECCV 2024
- ravi2024sam2          Ravi et al., "SAM 2: Segment Anything in Images and Videos", 2024
- kerbl2023gaussians    Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field
                        Rendering", SIGGRAPH 2023 (ACM TOG)
- ye2024gsplat          Ye et al., "gsplat: An Open-Source Library for Gaussian Splatting", 2024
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
-->
