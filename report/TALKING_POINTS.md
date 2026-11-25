# Talking points — NVS toy project

Material for the report, the email, and a follow-up meeting. Numbers and figures referenced
here live in `JOINT_SFM_AND_DELIVERABLES_SPEC.md` (Phase 1 / 6 results) and `outputs/`.

## 1. What the data actually is (the "aha" findings)

- **The video is a montage of 9 robot episodes** joined by hard cuts (ffmpeg scene detection,
  confirmed by watching). Each episode starts far from the table and pushes in toward the goblet.
- **The camera is on the robot's body/head**, not the wrist — it sees the whole arm.
- **Only the arm moves.** The goblet is reached for (at most nudged) and the bottle never moves.
  → The well-posed target is novel views of the static scene with the arm removed, which is
  what the example outputs show.
- **The camera only pushes straight in**, toward a near-planar table: most frame pairs are
  geometrically "planar or panoramic", i.e. almost no sideways baseline. This one property
  explains both the SfM failures and the novel-view failures.

## 2. SfM story (good "debugging as research" narrative)

- June: COLMAP 3.11 sequential matching registered **140/250** frames, split at the cuts.
- Lowering the init-pair angle 16° → 8° made it **worse** (141 → 2): COLMAP then starts from a
  weak pair nothing else can attach to. The 16° gate is protective here.
- June's conclusion that exhaustive matching "fails from repetitive texture" was **wrong** —
  on a clean database, exhaustive + default mapper registers **all 250**. The June run most
  likely reused a database with stale matches. Tested one variable at a time.
- Standalone GLOMAP 1.2 couldn't read either database version → used COLMAP 4.2.1's built-in
  `global_mapper` (GLOMAP merged into COLMAP).
- **COLMAP 4 runs agree on focal length fx≈fy≈516 px** across three different mappers; the 3.11
  models had inconsistent focal lengths (353/308, 714/525). Same features — 4.x's verification
  keeps ~14% more pairs with full 3D geometry, which are the ones that constrain focal length.
- **Lowest reprojection error ≠ best poses**: the calibrated global model (0.62 px, lowest) had
  one camera placed ~25× too far away, inflating gsplat's scene scale 9× and making it the
  worst of the COLMAP 4 models downstream.

## 3. Training with masks

- SAM2 arm masks (one seed frame, bidirectional propagation) → excluded from the gsplat loss by
  substituting GT into masked pixels (`torch.where`) — zero error and zero gradient for both
  L1 and SSIM.
- Gotchas: gsplat already uses a `"mask"` key (fisheye validity) that zeroes the *render*, so
  ours is a separate `"loss_mask"`; masks must be undistorted with the same maps as the images
  (nearest-neighbor) — verified by overlay.
- Result: the arm is **completely gone** from renders (July run without loss masks left a white
  haze), and regions it occluded are filled in from other views.

## 4. Evaluation methodology (worth defending)

- **Full-image metrics penalize removing the arm** (~12 dB gap). Masked PSNR/SSIM/LPIPS score
  only pixels outside the arm.
- **Shared held-out set by name** (31 frames, stratified per episode) so different SfM models
  are compared on the same frames; a common-subset table (17 frames) makes the June baseline
  comparable.
- Winner `c4_global`: 31.1 dB / 0.933 / 0.112 (masked, 31 frames). On frames both cover, COLMAP 4
  beats June by +0.3–0.5 dB and ~25% lower LPIPS — **the big win is coverage** (whole video vs half).
- Honest caveat: held-out frames skip each episode's first (far) frame, so the numbers measure
  interpolation along the robot's path, not extrapolation.

## 5. Novel views and failure cases

- Novel views = nudges from each real camera, re-aimed at the scene point it was looking at
  (median depth of its sparse points), offsets scaled by that distance.
- **Forward along the robot's path renders cleanly; sideways breaks** — coverage, not method.
  ±0.30 sideways failed almost everywhere.
- **Unseen-behind-the-arm hole**: in close-ups the arm always covers the same region, so a
  sideways move exposes floor no camera ever saw. Masking can't invent hidden content.
- **Near-camera "billboard" floaters**: renders are clean at the exact pose and moving forward,
  smeared after a small sideways move, and clean again further out. Tested and rejected the
  "floaters hidden in the mask" hypothesis. Interpretation: 3D overfitting from few,
  forward-only views — invisible to held-out metrics because held-out frames share the line of sight.
- Far "start of episode" views are weak (few training frames there).
- **Auto-exposure**: the lowest-scoring "good-looking" frame (75, 19 dB) is ~10% brighter in
  the real video than the model's average color; pose is sub-pixel correct. Per-image
  brightness correction: 19.1 → 27.4 dB; all 31 frames 31.1 → 32.8 dB (upper bound). Motivates
  per-image appearance models (gsplat app_opt / bilateral grid, wild-gaussians' embeddings)
  and matters for fair comparison with wild-gaussians' appearance-fitting eval protocol.

- **3DGS vs. ZeroNVS (same refs, same target cameras)** — opposite failure modes. 3DGS removes
  the arm and is geometrically faithful where observed, but smears off-path. ZeroNVS (direct
  diffusion sampling) is always clean-looking but keeps the arm — it renders *the robot* from
  the new viewpoint, closer to the literal task wording — hallucinates details, under-moves the
  camera, and isn't consistent across views. Full ZeroNVS (SDS → one NeRF) is the combination.
  Figure: `outputs/zeronvs/compare_3dgs_vs_zeronvs.png`.

## 6. Limitations → fixes (report section d)

- Narrow viewpoint coverage → monocular depth priors, opacity/scale regularization, sparse-view
  3DGS (FSGS, DNGaussian), or denser sampling of the far/approach frames.
- Regions hidden behind the arm → diffusion priors (ZeroNVS, CAT3D-style) to hallucinate them.
- Transient handling by masks vs. by the model: **masks win by ~4 dB** (31.1 vs 27.2 masked
  PSNR). wild-gaussians removes the arm too, but leaves a faint haze where it usually is and
  ghosts the goblet (the object the gripper keeps touching looks partly transient to it).
  Masks encode *which* object is transient; the price is human annotation (SAM2 clicks).

## 7. Process lessons (for a conversation, maybe not the report)

- Look at the data before engineering around a story about it (the goblet "moves" assumption
  cost a spec section; watching the video killed it in minutes).
- Change one variable at a time; the June 2×2 confound (8° + matcher) hid the real answer.
- Logs and commit messages from June made it possible to re-examine old decisions months later.

## 8. Questions / directions to raise with Pavlakos

- The task says "images of **the robot** from novel viewpoints" — I interpreted it as the static
  scene with the arm removed (matching the example outputs). Was that the intent?
- Natural follow-up: **reconstruct the robot itself** — the arm is articulated, and joint states
  are presumably available for robot data; an articulated/dynamic Gaussian model could render
  the arm from novel views too. Connects to articulated human/hand reconstruction.
- Generative priors vs. reconstruction for robot data with narrow, forward-only coverage.
