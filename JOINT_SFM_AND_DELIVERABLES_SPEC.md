# Joint SfM Experiment + Deliverables — Spec

**Date:** 2026-11-22
**Time box:** ~1 week of evenings. Report + email to Pavlakos by ~2026-12-06.
**Fallback if the time box runs out:** ship with the existing 140-frame baseline model,
with the experiment written up as "attempted, here's what failed and why".

This spec supersedes parts of `docs/superpowers/specs/2026-06-14-novel-view-synthesis-design.md`
(see §10). It covers: (1) an SfM + masking experiment, (2) the stage 06 novel-view rework,
(3) the report, (4) stretch goals.

---

## 1. Why — findings from the Nov 2026 review

1. **The input video is a montage of ~9 robot episodes** joined by hard cuts (ffmpeg scene
   cuts at ≈ 36.1, 70.1, 86.4, 96.9, 106.0, 128.5, 136.3, 151.9 s). Each episode starts
   from a similar far view of the table, approaches it, and reaches for the goblet. The camera
   is on the robot body/head (it sees the whole arm), not the wrist.
2. **COLMAP split at the cuts.** Sequential matching can't link across a cut, and within an
   episode the camera mostly moves straight toward a near-planar table, so most neighbor
   pairs are classified `PLANAR_OR_PANORAMIC` and the default 16° init triangulation angle
   is never met ("No good initial image pair found"). Result:
   - `sparse/0` = frames 108–249 (140 frames, the one used)
   - `sparse/2` = frames 71–107 (36)
   - `sparse/1` = frames 144, 208 (junk)
   - frames 0–70 never registered
   Also: only ~300–700 SIFT features per frame (480×480, compressed, textureless gray).
3. **Masks never reached gsplat training.** `04_train_gsplat.py` doesn't pass them and
   `simple_trainer.py` doesn't support them, so the arm trains in as white haze.
4. **Stages 05/06 render in the wrong coordinate frame.** gsplat trains with
   `normalize_world_space=True` (similarity + PCA alignment of the scene) and undistorts the
   OPENCV-model images; the scripts use raw COLMAP poses and distorted GT frames.
5. **Held-out metrics penalize arm removal.** GT frames contain the arm, renders don't.
   Baseline held-out (gsplat built-in, every 8th): PSNR 17.71 / SSIM 0.843 / LPIPS 0.211;
   per-image PSNR ranges 9.8 (frame 108 = model boundary) to 21.0.
6. **Example outputs** (`example output/`) show a static scene with **no robot**, the
   **goblet present**, and novel views that are **modest nudges** from the reference camera
   (one small shift; one larger shift + turn), re-aimed at the same scene content.
   480×480 PNG pairs.

## 2. Goals & success criteria

| Goal | Done when |
|---|---|
| SfM experiment | Table comparing the June baseline, the 3.11 2×2 + diagnostics, and the three COLMAP 4.2.1 mappers: frames registered in largest model, #models, per-episode coverage, reprojection error, intrinsics, plus downstream masked metrics |
| Masking experiment | Masked held-out metrics + visual grids for gsplat (arm masks in the loss) vs. wild-gaussians (no masks, arm handled as transient) |
| Deliverable | 25 references × 4 novel views from the best gsplat variant and wild-gaussians (all variants rendered for exploration) |
| Report | LaTeX PDF covering (a) approach, (b) results on 25 refs × 4, (c) failure cases, (d) limitations & fixes |
| Exit | Repo pushed, PDF linked, email sent |

**SfM winner rule:** most frames in the largest single model, provided mean reprojection
error < 1.0 px and downstream masked PSNR (gsplat arm-mask) on the shared held-out set is
not worse than tuned-COLMAP's by > 0.5 dB. Tie → prefer tuned COLMAP (more standard).

## 3. Decisions (from the interview)

| Topic | Decision |
|---|---|
| SfM variants | Baseline (existing, untouched) + a 2×2: {sequential + loop detection, exhaustive} matching × {COLMAP incremental (default 16° init angle), GLOMAP}, all on one shared feature extraction. Tests the June hypothesis that exhaustive failed from repetitive-texture false matches vs. the 16° init-angle failure. **Outcome:** superseded by COLMAP 4.2.1 exhaustive + {incremental, global, calibrated global} (see Phase 1 results) |
| Frames | Keep the existing 250 frames and arm masks (denser sampling shrinks baseline further; only densify a specific short episode if it fails in every variant) |
| Goblet | **Static — never masked.** Danny watched the video: the gripper reaches for it and at most nudges it slightly; it never actually moves. The bottle never moves either: **the arm is the only moving object** |
| Masking comparison | gsplat with arm masks vs. wild-gaussians with no masks |
| Trainer | Copy `simple_trainer.py` into the repo with a minimal, marked patch (loss masks + held-out list) |
| Held-out set | Shared list chosen from frames registered by every COLMAP 4 candidate, stratified across episodes; baseline evaluated on the subset inside 108–249 |
| Metrics | PSNR / SSIM / LPIPS computed only on pixels outside the arm mask |
| wild-gaussians eval | NerfBaselines' standard protocol (test-time appearance-code fit); noted in report |
| Visuals | PNG grids |
| Novel views | 2 small + 2 large nudges per reference, re-aimed at a look-at point; offset function written by Danny |
| References | 25, spread across episodes (~2–3 each), registered and not held out |
| Renderers | All variants render all 100 (exploration); report uses best gsplat + wild-gaussians |
| Report | LaTeX / Overleaf |
| ZeroNVS | Stretch 1: sampling-only on ~5 refs (3080 Ti). Stretch 2: full per-image SDS on a rented H100 |

## 4. Phase 0 — Housekeeping

- **Frame manifest** `scripts/01b_frame_manifest.py` → `data/frames_manifest.csv` with
  `frame, src_frame, time_s, episode`. Recover `src_frame` by re-running stage 01's
  deterministic selection (same `--stride/--target/--min-score`) **without** rewriting
  frames; assert re-encoded frames match the existing PNGs. `episode` comes from ffmpeg
  scene-cut detection (threshold 0.3); Danny eyeballs the boundaries once.
  ✅ Done: all 250 frames matched exactly. Episodes (extracted frame ranges):
  0: 0–36, 1: 37–70, 2: 71–86, 3: 87–96, 4: 97–105, 5: 106–128, 6: 129–135,
  7: 136–151, 8: 152–249. Episodes 0–1 = the never-registered frames; 2–4 = `sparse/2`;
  5–8 = `sparse/0`. All 8 cuts confirmed as hard cuts by watching the video (9 episodes).
  Episodes 2–4 still registered together: sequential matching compares each frame with
  its next ~10, and episodes 3–4 are only 9–10 frames long, so that window reaches across
  the cuts to views that overlap. Evidence that cross-episode matching works when views
  overlap.
- ✅ Fix README checkpoint name (`ckpt_29999_rank0.pt`).
- ✅ Move the untracked `*_run.txt` logs into `docs/run-logs/` and commit (they document
  the COLMAP/gsplat debugging story for the report).
- ✅ `.gitignore`: ignore `sfm/`, `logs/`; un-ignore
  `report/figures/*.png` (the global `*.png` rule would otherwise swallow them).
- Wire `nvs.validation.require_registration_rate` into the SfM stats step (report the
  rate; don't hard-fail the experiment).

## 5. Phase 1 — SfM experiment

Layout (each a gsplat-compatible dataset dir with `images/` symlink + `sparse/0`):
```
sfm/c4/baseline/      -> symlink to existing colmap/ (never modified)
sfm/c4/features.db    features + exhaustive matches (shared)
sfm/c4/incremental/   sfm/c4/global/   sfm/c4/global_vgc/
sfm/<3.11 runs>, sfm/diag/   historical 2×2 + one-variable diagnostics
```
Final script: `scripts/03a_sfm_experiment.sh` (COLMAP 4.x only).

**Shared front-end:** same CPU SIFT settings and arm masks as stage 03, then
`exhaustive_matcher` (250 frames ≈ 31k pairs). Keep feature settings unchanged so the
experiment isolates matching + mapping.

*(Original plan: tuned COLMAP 3.11 incremental at 8° + standalone GLOMAP in a `glomap`
env. Both failed for the reasons in the results below; superseded by COLMAP 4.2.1.)*

**Mappers (COLMAP 4.2.1, `colmap4` env):** incremental (default settings), `global_mapper`,
and `view_graph_calibrator` + `global_mapper`, each on its own DB copy, in parallel.
Largest model promoted to `sparse/0`, converted to TXT (`lib_sfm.sh: finalize_model`).

**Stats** `scripts/03c_sfm_stats.py` → `outputs/sfm_stats.csv` + printed table: registered
frames (largest model and total), #models, frames registered per episode, mean
reprojection error and mean track length (from `colmap model_analyzer`), registration rate.

**Results (2026-11-22):**

| Run | Registered (largest model) | Notes |
|---|---|---|
| baseline (June DB, default mapper) | 140 (rerun: 141) | reproducible |
| baseline DB, init angle 8° | 2 | lower angle → weak initial pair, nothing else registers |
| baseline DB, init_max_forward_motion 0.995 | 141 | forward-motion filter is not the bottleneck |
| seq_loop + COLMAP @ 8° | 13 | |
| seq_loop + COLMAP @ 16° | 6 | more loop pairs than the June DB (2257 vs 1425) → different initial pair → worse |
| **exhaustive + COLMAP @ 16°** | **250 / 250, one model** | 3478 points, reproj 0.91 px, track length 18.9 |
| exhaustive + COLMAP @ 8° | 2 | |
| seq_loop / exhaustive + GLOMAP 1.2 (standalone) | crash | on a 3.11 DB: 0 pairs in rotation averaging, "362 / 250 images in connected component" (ID mismatch); on a 4.2.1 DB: "SQL logic error". Needs a DB from exactly its bundled COLMAP version — abandoned in favor of COLMAP 4's built-in `global_mapper` |
| **COLMAP 4.2.1 exhaustive + incremental** | **250** | reproj 0.75 px |
| **COLMAP 4.2.1 exhaustive + `global_mapper`** | **250** | reproj 0.73 px; warns it lacks focal-length priors |
| **COLMAP 4.2.1 exhaustive + `view_graph_calibrator` + `global_mapper`** | **250** | reproj 0.63 px |

Estimated intrinsics (OPENCV model, 480×480):

| Model | fx | fy | k1 |
|---|---|---|---|
| June baseline (3.11, sequential) | 352.7 | 308.3 | −0.158 |
| 3.11 exhaustive incremental | 714.1 | 524.7 | 0.211 |
| 4.2.1 incremental | 517.7 | 514.1 | 0.017 |
| 4.2.1 global | 516.4 | 512.2 | 0.016 |
| 4.2.1 global + calibrator | 516.2 | 519.4 | 0.038 |

COLMAP 4 runs agree on fx≈fy≈516 px (≈50° FOV) via three different mappers; the 3.11
models' focal lengths are inconsistent. Same features in both versions (mean 549/frame);
4.2.1's verification keeps 13,657 vs 12,039 pairs, and 5,134 vs 4,490 with full 3D
(UNCALIBRATED) geometry — the pairs that constrain focal length. Wrong focal length
distorts depth, which matters most for extrapolated novel views.

**Decision:** COLMAP 4.2.1 (`colmap4` env) for SfM going forward; 3.11 runs are the
"before" story. Downstream gsplat picks among the three 4.2.1 models.

Sanity check (stock gsplat, no masks, every-8th split) on the 3.11 exhaustive model:
PSNR 19.35 / SSIM 0.847 / LPIPS 0.247 over 32 held-out frames. Episodes 0–1 (never
registered before) reach 22.8–28.2 dB; first frame of each episode (far views) 11.9–13.4 dB
with floaters but correct layout → coverage problem, not pose error. Episodes 2–4 low
mainly due to the arm in GT.

Takeaways: (1) the June conclusion that exhaustive matching fails from repetitive-texture
false matches is **not supported** — at default settings it registers everything; the June
failure most likely came from stale matches in a reused DB (the revert commit added
"clean DB per run"). (2) Incremental SfM is very sensitive to which initial pair it picks;
the 16° gate protects it. (3) Pose correctness of the 250-frame model is being checked
downstream with a gsplat sanity run.

**Note for report:** baseline differs from tuned COLMAP in both matcher and init angle —
it's a before/after, not a single-variable ablation. The three COLMAP 4 mappers *are*
single-variable (same database).

## 6. Phase 2 — Moved-goblet masks (DROPPED)

Dropped 2026-11-22: watching the full video showed the goblet never moves (the
gripper reaches for it and at most nudges it). The arm masks from stage 02 are the
only masks. The report should still mention the near-contact frames as a potential
source of small goblet artifacts.

## 7. Phase 3 — Trainer patch

**Status (2026-11-22): ✅ done** — `scripts/gsplat_trainer.py` (`NVSDataset`, masked pixels
take GT values via `torch.where`), `04_train_gsplat.py --masks --heldout` (viewer disabled
by default). Smoke-tested 500 steps; undistorted masks verified to align with undistorted
frames (overlay of frames 83, 92).

`scripts/gsplat_trainer.py` = copy of `third_party/gsplat/examples/simple_trainer.py`
(gsplat 1.5.3) with a header comment naming the source version, and changes fenced by
`# --- NVS PATCH ---` comments:

- `--mask-dir`: load the mask per image. **Gotcha:** the gsplat Parser undistorts images
  (OPENCV model) and crops to an ROI, so masks must go through the *same* undistortion maps
  + ROI crop, with nearest-neighbor interpolation.
- **Loss masking:** before L1/SSIM, replace masked pixels of the prediction with GT
  (`pred = m*pred + (1-m)*gt`). This zeroes both L1 and SSIM gradients in masked pixels
  without needing a masked SSIM implementation.
- `--heldout-list FILE`: frame names excluded from training and used as the val set,
  replacing `test_every`.

`04_train_gsplat.py` gains `--masks` and `--heldout` and calls the patched trainer.
Poses for held-out frames still come from SfM on all frames (standard practice; note in
the report).

## 8. Phase 4 — Held-out set + training matrix

**Status (2026-11-22):** `nvs/selection.py` + `scripts/09_select_frames.py` → 31 held-out
frames (≥1 per episode, never an episode's first frame; 17 inside the June baseline's
coverage) and 25 refs (2–5 per episode). Training matrix running (baseline, c4_incremental,
c4_global, c4_global_vgc). ⚠️ `global_vgc` has one mislocalized camera (frame 154 at 43×
vs. median 1.8 from center), inflating gsplat's scene scale to 43 (others ≈ 5) — despite
the lowest reprojection error (0.62 px). Global mapper is also non-deterministic across
runs (scene scale 17.9 → 43 between runs).

**Held-out list** `scripts/09_select_frames.py` → `data/heldout.txt` and `data/refs.txt`:
- Held-out: frames registered by all three COLMAP 4 models (currently all 250), ~1 in 8,
  **stratified per episode** (≥ 1 per episode that registered).
- References: 25 registered, non-held-out frames, ~2–3 per episode, evenly spaced within
  each episode.

**Runs** (30k steps each, `--heldout data/heldout.txt`):

| Run | SfM | Masks | Purpose |
|---|---|---|---|
| `gs-arm@baseline` | baseline | arm | SfM comparison (subset eval) |
| `gs-arm@c4_incremental` | sfm/c4/incremental | arm | SfM comparison |
| `gs-arm@c4_global` | sfm/c4/global | arm | SfM comparison |
| `gs-arm@c4_global_vgc` | sfm/c4/global_vgc | arm | SfM comparison |
| `wildgs@<winner>` | winner | none | masking comparison |
| `gs-nomask@baseline` | baseline | none | existing July run (every-8th split; reference only, not in the shared table) |

`gs-arm@<winner>` is the masked side of the masking comparison. SfM variants that
produce no usable model are skipped. Outputs: `outputs/<run>/`.

**wild-gaussians:** via NerfBaselines (`nb` env, `--backend conda`). TODO(verify): how
NerfBaselines takes a custom train/test split for a COLMAP dataset (likely
`train_list.txt` / `test_list.txt` in the data dir) — must match `data/heldout.txt`.

## 9. Phase 5 — Evaluation + grids

**Status (2026-11-22):** `05_eval_heldout.py` (uses the trainer's `NVSDataset`; masked +
full metrics; saves render/gt/mask PNGs) and `08_make_grids.py` (sheets + `heldout_table.csv`
with own-subset and common-subset means) written and smoke-tested; queued to run after
training.

**`scripts/05_eval_heldout.py` (rewrite):**
- Load cameras via the gsplat Parser with the *same* settings as training
  (`normalize=True`, undistortion), so poses, K, image size, and GT are in the training
  frame. Remove the raw-COLMAP path.
- Eval mask = arm, undistorted like the GT.
- PSNR from MSE over unmasked pixels; SSIM and LPIPS from their spatial maps
  (`lpips(..., spatial=True)`) averaged over unmasked pixels. Also report unmasked
  full-image metrics for comparison with the July numbers.
- wild-gaussians: take NerfBaselines' rendered held-out images and run the same metric
  code on them.
- Output `outputs/<run>/eval/metrics.json` (per-image + mean) and a combined
  `outputs/heldout_table.csv`.

**`scripts/08_make_grids.py`:** PNG contact sheets, ~6 held-out frames per sheet. Columns:
GT (with mask outline) | each run. Per-image masked PSNR under each tile. Output
`outputs/comparisons/heldout_XX.png`. Same script also makes novel-view sheets (§10).

## 10. Phase 6 — Stage 06 novel views (rewrite)

**Status / findings (2026-11-24):** `scripts/06_render_novel.py` (look-at nudges, presets),
run on the winner `gs-arm@c4_global`.

Winner selection (masked metrics, `outputs/comparisons/heldout_table.csv`): c4_global best on
all three masked metrics over 31 frames (31.13 dB / 0.933 / 0.112); on the 17 frames the June
baseline also covers, COLMAP 4 runs beat it by +0.3–0.5 dB and ~25% lower LPIPS. Masks
remove the arm completely in held-out renders (no haze); occluded table/bottle filled in.

Novel-view behavior:
- ±0.30 sideways + up: breaks down almost everywhere (camera only pushes straight in, so
  there's no data to the side). Replaced by presets `deliverable` and `sweep`.
- Episode 8 close-ups: a dark region appears on the left after small sideways moves —
  the floor behind the arm, which the arm *always* covers there, was never observed.
  Masking removes the arm but can't invent what it hid.
- **Near-camera "billboard" floaters** (refs 94/99/104): renders at the exact reference pose
  and after a forward move are clean; a 0.05 sideways or backward move shows a large smear;
  the smear disappears again at 0.15–0.20 sideways (camera moves past it). Hypothesis
  "floaters hidden in the masked arm region" was tested and rejected (exact-pose render is
  clean in the arm region). Interpretation: with few frames per episode and forward-only
  motion, 3DGS explains views with near-camera Gaussians that align only from the training
  line of sight — 3D overfitting. Held-out PSNR (31 dB) doesn't see it because held-out
  frames lie on the same line of sight.
- **Frame 75 (19.1 dB) is auto-exposure, not geometry**: render uniformly ~10% darker in
  all channels, sub-pixel shift (pose fine); removing the per-image brightness offset gives
  27.4 dB. Across 31 held-out frames: only 2 shift >3% (75: −0.10, 117: −0.07), but per-image
  brightness correction lifts the masked mean 31.12 → 32.79 dB (upper bound — uses GT).
  Implication: wild-gaussians' eval protocol (fits a per-image appearance code) gets a
  ~1.7 dB head start unrelated to geometry → report gsplat raw AND brightness-corrected.
- **wild-gaussians vs. masks** (same SfM `c4_global`, same 31 held-out frames, masked metrics;
  wild-gaussians 70k steps via NerfBaselines, default protocol — no test-time appearance
  fitting; its masks undistorted by NerfBaselines' own warp, verified 0.00-level GT match):
  gsplat+masks 31.13 / 0.933 / 0.112 vs. wild-gaussians 27.16 / 0.898 / 0.150 (common-17:
  31.65 vs 27.97). wild-gaussians also removes the arm, but leaves a faint gray haze where the
  arm usually is and a doubled/ghosted goblet (the object the gripper keeps reaching for —
  treated as partly transient). Masks encode "arm, not goblet"; a learned transient model
  can't. Cost of masks: SAM2 point annotation. Sheets: `outputs/comparisons_wildgs/`.
- Fix directions for the report: monocular depth priors, opacity/scale regularization,
  sparse-view 3DGS (FSGS, DNGaussian), diffusion priors (ZeroNVS) for unobserved regions.

**Canonical frame:** novel poses are generated in the **COLMAP world frame** of the
winning SfM model; each renderer converts (gsplat: apply `parser.transform`; wild-gaussians:
NerfBaselines' camera convention). One set of poses serves all variants.

**Per reference camera:**
1. Look-at point = ref camera center + median depth of the sparse 3D points it observes,
   along its optical axis.
2. `novel_offsets(ref_pose, look_at, distance) -> 4 poses` — **written by Danny**: 2 small
   + 2 large nudges (e.g. small ≈ lateral shift of a few % of the look-at distance; large ≈
   bigger shift + vertical component), each re-aimed at the look-at point. Magnitudes
   scale with look-at distance so they behave the same in close and far shots.
3. Render 480×480, same intrinsics as the reference (undistorted).

Outputs per run: `outputs/<run>/novel/ref{frame:05d}_orig.png`, `ref{frame:05d}_view{k}.png`.
Grid sheets: ref | 4 views, one row per reference, for each run.

`nvs/trajectory.py`'s orbit helpers stay for reference; tests updated or added for the
look-at computation (pure logic, no GPU).

## 11. Phase 7 — Report (LaTeX / Overleaf)

1. **Introduction:** task, the input video (montage of episodes, robot-mounted camera),
   target = static scene without the robot.
2. **Approach (a):** pipeline figure (frames → SAM2 masks → COLMAP 4 SfM {incremental, global} →
   {gsplat + masks, wild-gaussians} → eval / novel views).
3. **SfM analysis:** cuts + low baseline + planar dominance → fragmentation;
   sfm_stats table; per-episode coverage figure.
4. **Results (b):** shared held-out table (masked + unmasked), held-out grids, 25 × 4
   novel-view grids (best gsplat, wild-gaussians).
5. **Failure cases (c):** arm haze without loss masks (July run), model-boundary frame
   108, goblet artifacts from near-contact frames (if any), large-offset extrapolation holes/floaters,
   anything new the experiment surfaces.
6. **Limitations & fixes (d):** sparse viewpoint coverage per episode, dynamic objects,
   low-texture features (→ SuperPoint/LightGlue), wild-gaussians eval protocol caveat,
   diffusion priors (ZeroNVS) for unobserved regions.

Figures are exported from `outputs/comparisons/` into `report/figures/` (committed);
`outputs/` stays gitignored. Pull outputs to the Mac with
`rsync -av --exclude 'ckpts/' dannyyoustra@fedora:Documents/Novel-View-Synthesis-Project/outputs/ ./outputs/`.

## 12. Stretch goals (only after Phase 7 is drafted; the email does not wait on these)

**S1 — ZeroNVS sampling-only (3080 Ti):** separate `zeronvs` env (py3.8 / cu118 /
tiny-cuda-nn, per `docs/gpu-verification-checklist.md` #3). Sample the diffusion model
directly (image + relative pose → novel view, no SDS/NeRF) for ~5 references using the
same 4 offsets converted to ZeroNVS's relative-pose convention. Qualitative side-by-side vs.
3DGS. Not view-consistent; say so.

**S1 status (2026-11-25): ✅ done — all 25 refs × 4 deliverable views** (`outputs/zeronvs/`,
comparison `outputs/zeronvs/compare_3dgs_vs_zeronvs.png`). `scripts/07_run_zeronvs.py` samples
the ZeroNVS LDM directly (DDIM 50 steps, CFG 3.0, ~6 s/ref for 5 views on the 3080 Ti) with
the same reference images and target cameras as gsplat; scale = 20th-pct SfM depth; OpenCV→
OpenGL axes verified (identity ≈ reference; right → content left; forward → zoom in).
Checkpoint: released file embeds a pickled Lightning callback → converted once (trusted load,
EMA folded in) to `zeronvs_weights.pt` (5.15 GB), loaded with `weights_only=True`.
Findings: ZeroNVS never produces floaters but keeps the arm (it's in the conditioning image —
it renders the robot from the new viewpoint), hallucinates details (ref 110 bottle → crumpled
shape; ref 240 goblet smeared), under-moves the camera, and views aren't mutually consistent.
3DGS is faithful where observed but brittle off-path → complementary failure modes; full
ZeroNVS (S2, SDS distillation) is exactly the combination.

**S2 — Full ZeroNVS on a rented H100:** per-image SDS NeRF distillation as in the paper
(~3 h/image on an A100 per the paper; expect somewhat less on H100 — verify). Run 2–5
references. Budget: check current H100 hourly rates before starting (roughly $2–4/hr at
time of writing) and cap total spend up front. TODO(verify): CUDA 11.8 / torch 2.0.1 /
tiny-cuda-nn build for sm_90.

## 13. Schedule (evenings)

| # | Work |
|---|---|
| 1 | Phase 0 + start Phase 1 (shared DB, exhaustive match, both mappers running) |
| 2 | SfM stats; pick winner. Start trainer patch |
| 3 | Trainer patch + mask undistortion; held-out/ref selection |
| 4 | Training matrix (gsplat runs ~10 min each; wild-gaussians env build + train) |
| 5 | Eval rewrite + grids; stage 06 rewrite (Danny: `novel_offsets`) |
| 6–7 | Report draft in Overleaf; README/spec updates; email |

## 14. Risks & fallbacks

| Risk | Fallback |
|---|---|
| ~~Tuned COLMAP still fragments~~ | Resolved: exhaustive at defaults registers all 250 |
| ~~GLOMAP install conflicts~~ | Standalone GLOMAP incompatible with both DB versions; replaced by COLMAP 4 `global_mapper` |
| Global-mapper poses corrupted by residual arm outliers | Compare reprojection error + downstream PSNR (winner rule catches this) |
| Mask/undistortion misalignment | Overlay check on a few undistorted frames before training |
| NerfBaselines custom split unclear | Evaluate wild-gaussians on its own split and label it clearly as not directly comparable |
| wild-gaussians env build fails | Drop it; masking comparison becomes gsplat arm-mask vs. the July no-mask run |
| Time box exceeded | Ship with whatever is finished + baseline; experiment goes in the report as in-progress |

## 15. Doc updates

- Design spec §2: replace "eye-in-hand" with "robot-mounted camera (body/head); video is a
  montage of ~9 episodes with hard cuts".
- Design spec §5 stage 03: sequential → exhaustive + mapper variants; stage 06: orbits →
  per-reference look-at nudges.
- README: new stages/flags, `colmap4` env (`conda create -n colmap4 -c conda-forge "colmap=4.2.1=cpu*"`), checkpoint name, rsync tip.
- `docs/gpu-verification-checklist.md`: add NerfBaselines split + ZeroNVS sm_90 items.
