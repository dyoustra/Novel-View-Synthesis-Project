---
title: "Novel View Synthesis of a Robot Manipulation Scene"
author: "Danny Youstra"
date: "December 2026"
bibliography: references.bib
---

# Overview

Given a ~4 minute video of a robot arm moving and manipulating objects on a table, I worked to render new scene images from camera viewpoints not originally portrayed in the source content. My Novel View Synthesis (NVS) pipeline first estimated camera poses from the source content, fitted a 3D scene representation [@mildenhall2020nerf; @kerbl2023gaussians], applied slight offsets to the estimated camera positions of certain frames, and rendered the scene from that perspective.

The source video is a montage of 9 distinct episodes with hard cuts. The camera position relative to the robot arm remains constant, as it is mounted directly behind the arm in every episode. Each episode mostly contains some forward motion to start, some slight sideways motion and/or rotation, and ends with arm manipulation. Although the arm occasionally touches the goblet/bottle on the table, they are never significantly moved, meaning we didn't have to mask those objects out of the 3D representation.

An interactive viewer of the reconstruction, where you can click any recorded camera and compare the render with the real frame, is at <https://nvs.dannyyoustra.com>.

![First frame of each of the 9 episodes: each starts at a different distance and direction,
then drives toward the table.](figures/fig_episodes.png){width=42%}

# Approach

<!--
GOAL: describe the FINAL pipeline so someone could re-implement it: one figure, one short
paragraph per stage. The debugging history (first attempt, 8-degree test, GLOMAP) goes in (c),
not here. Stage numbers match scripts/0N_*.py; mention the repo once.
-->

The task spec presented two different recommended directions, and I was curious to explore both paths and see how they both performed on this example. As such, the pipeline splits halfway through depending on whether you'd like to use the traditional 3D Gaussian representation or diffusion-based ZeroNVS [@sargent2024zeronvs] to generate your novel views.

![Pipeline. Arm masks (magenta, dashed) are used in three places: SfM feature extraction, the
training loss, and evaluation. Gray dashed boxes are the comparison baselines.](figures/fig_pipeline.png){width=100%}

The source video is first broken down into clear discrete frames, around one per second, keeping the sharpest frame in each time window (episode boundaries come from ffmpeg's scene-cut detection). Then I chose a seed frame where the entire robot arm and hand was large, in frame, and clearly visible. Then, by manually marking coordinates `12,270 50,230 100,160 171,153 195,196 212,191 222,182 229,236 263,330 324,281`, I handed off the single-frame mask to Meta's video segmentation model SAM2 [@ravi2024sam2]. It segmented the object bounded by my coordinates and tracked it across the rest of the frames (in both directions from the seed frame `85`).

![Seed coordinates for arm mask](figures/fig_sam2_clicks.png){width=70%}

We then use this mask in two steps: first, by excluding the arm from the next Structure from Motion (SfM) step [@schoenberger2016sfm], where 3D camera poses are derived from the video frames by identifying and matching common features across multiple overlapping 2D images. The arm is excluded from these features. I decided to exhaustively match every pair of frames to find better links across hard cuts between episodes, as similar positions sometimes showed up at far-apart timestamps in the source video. The global mapper, built into COLMAP 4.2.1 as GLOMAP [@pan2024glomap], then solves all rotations, then (X,Y,Z) positions, at once. This prevented a dependency on a "good" starting pair of frames. SfM also triangulates a sparse, colored 3D point cloud, which initializes the 3D Gaussians.

Second, the mask then excludes the only (significantly) moving object throughout the entire video from 3D Gaussian Splatting (3DGS) [@kerbl2023gaussians] via `gsplat` [@ye2024gsplat], giving us the shape and orientation of our scene. I held out 31 frames across all 9 episodes from the training set for later comparison. Out of my own interest, I decided to also try the `wild-gaussians` framework [@kulhanek2024wildgaussians], which takes the raw SfM camera poses without the SAM2 arm mask, automatically learning which pixels are transient.

From there, it's just a matter of rendering views from different coordinates than those provided by the SfM source frames. I compared the synthesized view output with 3 separate metrics: PSNR, SSIM [@wang2004ssim], and LPIPS [@zhang2018lpips], out of curiosity how neural network activation difference might differ from raw pixel difference. During training, the render's pixels inside the arm mask are replaced with the real photo's pixels before computing the loss, so the arm contributes no error and is never learned. The metrics likewise ignore the masked pixels.

# Results

## Quantitative Comparison: `gsplat` 3DGS vs `wild-gaussians`

| Method                     | Frames | PSNR ↑    | SSIM ↑    | LPIPS ↓   |
|:---------------------------|:------:|:---------:|:---------:|:---------:|
| **`gsplat` + arm masks**   | **31** | **31.13** | **0.933** | **0.112** |
| `wild-gaussians`, no masks | 31     | 27.16     | 0.898     | 0.150     |

Table: Held-out metrics, computed only on pixels outside the arm mask (31 frames across all 9 episodes).

The masked `gsplat` model beats `wild-gaussians` on all three metrics, by about 4 dB in PSNR. The choice of SfM mapper mattered much less: two other COLMAP 4 mappers scored within 0.4 dB of the one used here.

![Held-out frames from episodes 1-3, masked PSNR under each. Ours removes the arm and fills in
the table and bottle it hid from other views; wild-gaussians also removes the arm but leaves a
faint haze where it usually is and a ghosted goblet.](figures/fig_heldout_ep1-3_wide.png){width=100%}

![Novel views for 5 of the 25 references (all 25 in Appendix A). Columns: real reference, then
right 0.08, left 0.08, right 0.15, and forward 0.15 + right 0.05 (fractions of the look-at
distance).](figures/fig_novel_deliverable_00.png){width=80%}

### Qualitative Comparisons
`wild-gaussians` does a good job of removing nearly the entire arm, but leaves a faint haze where the arm usually is and a much more hazy, transient, almost ghosted goblet. The lack of a precise, human-defined mask on which exact object is transient shows especially for non-transient objects overlapping with transient ones that should be masked by SAM2.

`ZeroNVS` looks like a diffusion model. It doesn't suffer from the same gaussian-induced smearing and the objects look well-defined given the quality, but inconsistent hallucinated details of the background floor, wall, lighting, and the objects on the table are much more common. It's more capable of large camera transformations from source frames without devolving into gaussian smears, but is more unfaithful to the original training views.

![Same references and target cameras: 3DGS vs. ZeroNVS (direct diffusion sampling).](figures/fig_3dgs_vs_zeronvs.png){width=100%}

# Failure cases

**SfM fragmentation (first attempt).**

I originally ran COLMAP 3.11 with sequential, *not* exhaustive, matching. It seemed the standard pipeline according to the repo's documentation. However, sequential matching only registered 140/250 frames, completely leaving out the first two episodes (frames 0-70). I was using a tool that I didn't fully understand, but that failure taught me about how the hard-cut episodic structure of the video content wasn't compatible with a sequential matching algorithm. Additionally, forward-only motion over a flat table didn't carry much depth information for those initial frames. I was forced to look more deeply into how COLMAP works, conceptually, after which I toyed around with some run options like the triangulation angle before realizing that exhaustive matching would register all 250 frames. Switching to COLMAP 4.2.1 and its global mapper then gave consistent camera intrinsics (the 3.11 runs estimated very different focal lengths for x and y).

![First attempt without loss masks: the moving arm is averaged into a white haze (left: real,
right: render).](figures/fig_july_arm_haze.png){width=55%}

**Off-path views and smearing**

When creating novel views for this report, I first tried some greater offsets from the SfM-known camera poses. I noticed that, especially for large horizontal camera translations, the render would look terrible with a lot of smearing. At first, I thought it likely had to do with issues in my arm mask, as there was a good amount of white smear being rendered. I now believe that the small frame sample size per episode, combined with repetitive small forward movement, caused the 3D gaussians to overfit that specific camera path. Sideways translations miss that line of sight.

![Same references at the exact pose, right 0.05, back 0.05, and forward 0.05: clean at the
exact pose and moving forward, smeared after a small sideways move.](figures/fig_billboard_test.png){width=50%}

# Limitations

One key limitation was the fact that nearly all of the movement in the source video was forward view movement. Because there's not much more marginal information gained by a camera move forward from the previous frame, I found that a lot of the valuable SfM information came from episode changes rather than forward movement or arm manipulation. This could be addressed during capture, by adding sideways or orbiting camera motion around the table, or during reconstruction, with methods designed for sparse, narrow viewpoint coverage that add depth priors or regularize against floaters, such as FSGS [@zhu2024fsgs] and DNGaussian [@li2024dngaussian].

The arm never truly picked up and moved the goblet, but it did nudge it and modify its position and rotation for a few frames at a time. This fuzzed the 3D position of these objects slightly. This could be addressed by manually excluding these manipulation frames from SfM feature extraction.

# Appendix A. All novel views (25 references x 4)

![References 1-5](figures/fig_novel_deliverable_00.png){width=80%}

![References 6-10](figures/fig_novel_deliverable_01.png){width=80%}

![References 11-15](figures/fig_novel_deliverable_02.png){width=80%}

![References 16-20](figures/fig_novel_deliverable_03.png){width=80%}

![References 21-25](figures/fig_novel_deliverable_04.png){width=80%}

# Appendix B. Reproducibility

Code and step-by-step instructions are at <https://github.com/dyoustra/Novel-View-Synthesis-Project>; the README lists every stage, command, and environment. An interactive viewer of the final reconstruction (click any recorded camera to compare the render with the real frame) is at <https://nvs.dannyyoustra.com>.

Everything ran on one NVIDIA RTX 3080 Ti (12 GB) under Fedora, with structure-from-motion on the CPU. Each tool has its own conda environment because their CUDA versions conflict: `gsplat` 1.5.3 (PyTorch, CUDA 13), COLMAP 4.2.1, `wild-gaussians` through NerfBaselines 1.2.12 [@kulhanek2024nerfbaselines] (CUDA 11.8), and ZeroNVS sampling (PyTorch 2.0.1, CUDA 11.8). Approximate runtimes: frame extraction a few seconds, SfM about 5.5 minutes, `gsplat` training about 6 minutes, `wild-gaussians` about 56 minutes, and ZeroNVS a few seconds per reference frame.

# References

::: {#refs}
:::
