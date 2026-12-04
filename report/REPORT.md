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

<!--
RECONSTRUCTION (2-3 sentences, no table): a first attempt (COLMAP 3.11, sequential matching)
registered 140/250 frames in 3 pieces, missing episodes 0-4 almost entirely; the final setup
registers all 250 in one model (camera plot). The failure is analyzed in (c).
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

| Method (metrics outside the arm mask) | Held-out frames | PSNR ↑ | SSIM ↑ | LPIPS ↓ | On the 17 shared frames: PSNR / LPIPS |
|---|---|---|---|---|---|
| 3DGS + masks, first-attempt SfM | 17 | 31.34 | 0.917 | 0.138 | 31.34 / 0.138 |
| **3DGS + masks, final SfM** | **31** | **31.13** | **0.933** | **0.112** | **31.65 / 0.103** |
| wild-gaussians (no masks), final SfM | 31 | 27.16 | 0.898 | 0.150 | 27.97 / 0.134 |

![Held-out frames from episodes 1-3, masked PSNR under each. The arm is removed and the table
and bottle it hid are filled in from other views; the first attempt never registered these
frames.](figures/fig_heldout_ep1-3.png)

![Novel views for 5 of the 25 references (all 25 in Appendix A). Columns: real reference, then
right 0.08, left 0.08, right 0.15, and forward 0.15 + right 0.05 (fractions of the look-at
distance).](figures/fig_novel_deliverable_00.png)

<!--
COMPARISONS (a few sentences each)
- wild-gaussians: removes the arm too, but leaves a faint haze where the arm usually is and a
  doubled, ghosted goblet: the object the gripper keeps reaching for looks partly transient to
  it. Masks encode WHICH object is transient; the price is human annotation (SAM2 clicks).
- ZeroNVS: the opposite failure mode from 3DGS. Never smears and always looks clean, but it
  keeps the arm (it's in the input image, so it renders the robot from the new viewpoint),
  invents details (ref 110's bottle becomes a crumpled shape), often moves the camera less
  than requested, and its views aren't consistent with each other. 3DGS is faithful where
  observed but smears off the robot's path. Full ZeroNVS (score distillation into one NeRF) is
  designed to combine the two.
-->

![wild-gaussians vs. masks on held-out frames: note the haze and the ghosted goblet.](figures/fig_wildgs_vs_masks.png)

![Same references and target cameras: 3DGS vs. ZeroNVS (direct diffusion sampling).](figures/fig_3dgs_vs_zeronvs.png)

# (c) Failure cases

<!--
GOAL: four main failures, each as WHAT you see -> WHY -> the TEST you ran. The tests are the
point: they show you can tell a hypothesis from a conclusion. Then two one-liners.
-->

**1. SfM fragmentation (first attempt).**

<!--
WHAT: COLMAP 3.11 with sequential matching registered 140/250 frames in 3 models; frames 0-70
(episodes 0-1) never registered.
WHY: hard cuts break sequential matching, and forward-only motion over a near-flat table means
most frame pairs carry almost no depth information, so COLMAP's incremental mapper never finds
a starting pair with a >=16 degree triangulation angle.
TESTS (one variable at a time, same database): lowering that angle to 8 degrees made it worse
(141 -> 2 frames); relaxing the forward-motion limit changed nothing; exhaustive matching on a
clean database registered all 250. (An earlier exhaustive attempt had collapsed to 2 frames and
was blamed on repetitive floor texture; the evidence points to stale matches in a reused
database instead.)
CHECK: what is a triangulation angle, and why does incremental SfM need a good starting pair?
-->

**2. Off-path views: "billboard" floaters.**

<!--
WHAT: sideways moves produce smears (+-0.30 broke down almost everywhere), and in a distance
sweep some references look WORSE at small offsets than at large ones.
TEST: the exact reference pose renders clean, and so does a forward move, but a 0.05
sideways move shows a large smear. Rejected hypothesis: floaters hidden inside the arm mask
(the exact-pose render is clean in the arm region).
WHY (interpretation): with few frames per episode, all moving forward, 3DGS can explain each
training view with Gaussians near the camera that only line up from that line of sight
(overfitting in 3D). Held-out frames share that line of sight, so held-out metrics miss it.
-->

![Same references at the exact pose, right 0.05, back 0.05, and forward 0.05: clean at the
exact pose and moving forward, smeared after a small sideways move.](figures/fig_billboard_test.png)

**3. Regions the arm always hid.**

<!--
WHAT: in episode-8 close-ups, a dark region appears on the left after a small sideways move
(Appendix A, last sheet, view 1).
WHY: the arm covers that part of the frame in every close-up, so no training camera ever saw
the floor behind it. Masking removes the arm but can't create unseen content; that's what
generative priors (like ZeroNVS) are for.
-->

**4. Far "start of episode" views.**

<!--
WHAT: the first frame of each episode (a far view) fills with floaters (11.9-13.4 dB in an
earlier unmasked test), though the layout is correct (Appendix C).
WHY: each episode spends only ~1-2 s far from the table, so there are few training views
there; floaters placed for the close-ups sit in the far views' line of sight.
NOTE: the held-out set deliberately skips episode first frames (scarce training data), so the
31.1 dB average doesn't include this weakness. Say so.
-->

<!--
TWO ONE-LINERS
- Auto-exposure: frame 75 scores 19.1 dB but its geometry is right. The render is uniformly
  ~10% darker (pose error < 0.1 px); removing the brightness offset gives 27.4 dB. Only 2/31
  frames are affected, but per-image brightness correction would lift the average to
  32.8 dB (upper bound).
- Lowest reprojection error != best model: one SfM variant had the lowest error (0.62 px) but
  placed one camera ~25x too far away, which inflated gsplat's scene scale ~9x; it scored worst
  of the final-pipeline variants downstream.
-->

# (d) Limitations and how to address them

One key limitation was the fact that nearly all of the movement in the source video was forward view movement. Because there's not much more marginal information gained by a camera move forward from the previous frame, I found that a lot of the valuable SfM information came from episode changes rather than forward movement or arm manipulation. (how to address?)

The arm never truly picked up and moved the bottle or the goblet, but it did nudge both of them and modify their position and rotation for a few frames at a time. This fuzzed the 3D position of these objects slightly. This could be addressed by manually excluding these manipulation frames from SfM feature extraction.

We can't see the robot, as it's fully masked away! (how to address)
<!--
GOAL: compact list, limitation -> what it causes -> fix. 4-6 bullets.
1. Unseen regions behind the arm (-> failure 3): generative priors, e.g. full ZeroNVS (score
   distillation) or diffusion inpainting of the 3DGS renders.
2. Exposure changes: per-image appearance embeddings (as in wild-gaussians) or gsplat's
   appearance/bilateral-grid options.
3. Evaluation measures interpolation along the robot's path; large moves are judged only by eye.
-->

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
