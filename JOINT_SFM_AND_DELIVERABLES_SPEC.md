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
   from a similar far view of the table, approaches it, and grasps the goblet. The camera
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
| SfM experiment | Table comparing baseline / tuned COLMAP / GLOMAP: frames registered in largest model, #models, per-episode coverage, mean reprojection error, plus downstream masked metrics |
| Masking experiment | Masked held-out metrics + visual grids for gsplat (arm mask), gsplat (arm + moved-goblet mask), wild-gaussians (no masks) |
| Deliverable | 25 references × 4 novel views from the best gsplat variant and wild-gaussians (all variants rendered for exploration) |
| Report | LaTeX PDF covering (a) approach, (b) results on 25 refs × 4, (c) failure cases, (d) limitations & fixes |
| Exit | Repo pushed, PDF linked, email sent |

**SfM winner rule:** most frames in the largest single model, provided mean reprojection
error < 1.0 px and downstream masked PSNR (gsplat arm-mask) on the shared held-out set is
not worse than tuned-COLMAP's by > 0.5 dB. Tie → prefer tuned COLMAP (more standard).

## 3. Decisions (from the interview)

| Topic | Decision |
|---|---|
| SfM variants | Baseline (existing, untouched) + a 2×2: {sequential + loop detection, exhaustive} matching × {COLMAP incremental @ 8° init angle, GLOMAP}, all on one shared feature extraction. Tests the June hypothesis that exhaustive failed from repetitive-texture false matches vs. the 16° init-angle failure |
| Frames | Keep the existing 250 frames and arm masks (denser sampling shrinks baseline further; only densify a specific short episode if it fails in every variant) |
| Goblet | Compare three: gsplat arm-only mask, gsplat arm + moved-goblet mask, wild-gaussians (no masks) |
| "Moved goblet" | **Manual** ranges in extracted frame numbers, written by Danny |
| Trainer | Copy `simple_trainer.py` into the repo with a minimal, marked patch (loss masks + held-out list) |
| Held-out set | Shared list chosen from frames registered by **both** tuned COLMAP and GLOMAP, stratified across episodes; baseline evaluated on the subset inside 108–249 |
| Metrics | PSNR / SSIM / LPIPS computed only on pixels outside (arm ∪ moved-goblet) |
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
  5–8 = `sparse/0`. Cuts at 86.4 s / 96.9 s may be fast motion rather than true cuts
  (episodes 2–4 registered together) — check while marking goblet ranges.
- ✅ Fix README checkpoint name (`ckpt_29999_rank0.pt`).
- ✅ Move the untracked `*_run.txt` logs into `docs/run-logs/` and commit (they document
  the COLMAP/gsplat debugging story for the report).
- ✅ `.gitignore`: ignore `sfm/`, `masks_goblet/`, `masks_arm_goblet/`; un-ignore
  `report/figures/*.png` (the global `*.png` rule would otherwise swallow them).
- Wire `nvs.validation.require_registration_rate` into the SfM stats step (report the
  rate; don't hard-fail the experiment).

## 5. Phase 1 — SfM experiment

Layout (each a gsplat-compatible dataset dir with `images/` symlink + `sparse/0`):
```
sfm/baseline/       -> symlink to existing colmap/ (never modified)
sfm/shared.db       features + exhaustive matches (shared by both new variants)
sfm/colmap_tuned/
sfm/glomap/
```

**Shared front-end:** same CPU SIFT settings and arm masks as stage 03, then
`exhaustive_matcher` (250 frames ≈ 31k pairs). Keep feature settings unchanged so the
experiment isolates matching + mapping.

**Tuned COLMAP:** `colmap mapper` on a copy of `shared.db` with
`--Mapper.init_min_tri_angle 8` (retry at 4 if it still fragments). Extend
`scripts/03_run_colmap.sh` with `--matcher {sequential,exhaustive}` and
`--init-min-tri-angle N`; defaults reproduce the current baseline.

**GLOMAP:** install into a **separate** conda env (`glomap`, conda-forge) so the `nvs`
env's COLMAP 3.11.1 is untouched. `glomap mapper --database_path ... --image_path ...
--output_path sfm/glomap/sparse`. New `scripts/03b_run_glomap.sh`.

**Both:** promote largest model to `sparse/0` (existing logic), convert to TXT.

**Stats** `scripts/03c_sfm_stats.py` → `outputs/sfm_stats.csv` + printed table: registered
frames (largest model and total), #models, frames registered per episode, mean
reprojection error and mean track length (from `colmap model_analyzer`), registration rate.

**Note for report:** baseline differs from tuned COLMAP in both matcher and init angle —
it's a before/after, not a single-variable ablation. Tuned COLMAP vs. GLOMAP *is*
single-variable (same database).

## 6. Phase 2 — Moved-goblet masks

1. Danny flips through `data/frames/` and writes `data/goblet_moved.csv`:
   `start_frame,end_frame,seed_frame,points` — ranges where the goblet is off its rest
   spot (grasped, lifted, or set down elsewhere), plus one seed frame + click points per
   range.
2. `scripts/02b_goblet_masks.py`: run SAM2 (bidirectional, as in stage 02) **within each
   range only**, seeded from that range's clicks. Output goblet masks.
3. Union with arm masks → `masks_arm_goblet/` (same convention as `masks/`: white = keep,
   black = ignore). Arm-only masks stay in `masks/`.
4. Spot-check overlays for every range (reuse the overlay snippet from the review).

The goblet is still trained from every frame where it's at rest, so masking it in moved
frames does not remove it from the scene.

## 7. Phase 3 — Trainer patch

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

**Held-out list** `scripts/09_select_frames.py` → `data/heldout.txt` and `data/refs.txt`:
- Held-out: frames registered by both tuned COLMAP and GLOMAP, ~1 in 8, **stratified per
  episode** (≥ 1 per episode that registered).
- References: 25 registered, non-held-out frames, ~2–3 per episode, evenly spaced within
  each episode.

**Runs** (30k steps each, `--heldout data/heldout.txt`):

| Run | SfM | Masks | Purpose |
|---|---|---|---|
| `gs-arm@baseline` | baseline | arm | SfM comparison (subset eval) |
| `gs-arm@colmap_tuned` | colmap_tuned | arm | SfM comparison |
| `gs-arm@glomap` | glomap | arm | SfM comparison |
| `gs-armgoblet@<winner>` | winner | arm + goblet | goblet comparison |
| `wildgs@<winner>` | winner | none | goblet comparison |
| `gs-nomask@baseline` | baseline | none | existing July run (every-8th split; reference only, not in the shared table) |

`gs-arm@<winner>` serves as the arm-only goblet variant. Outputs: `outputs/<run>/`.

**wild-gaussians:** via NerfBaselines (`nb` env, `--backend conda`). TODO(verify): how
NerfBaselines takes a custom train/test split for a COLMAP dataset (likely
`train_list.txt` / `test_list.txt` in the data dir) — must match `data/heldout.txt`.

## 9. Phase 5 — Evaluation + grids

**`scripts/05_eval_heldout.py` (rewrite):**
- Load cameras via the gsplat Parser with the *same* settings as training
  (`normalize=True`, undistortion), so poses, K, image size, and GT are in the training
  frame. Remove the raw-COLMAP path.
- Eval mask = arm ∪ moved-goblet, undistorted like the GT.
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
2. **Approach (a):** pipeline figure (frames → SAM2 masks → SfM {COLMAP, GLOMAP} →
   {gsplat + masks, wild-gaussians} → eval / novel views).
3. **SfM analysis:** cuts + low baseline + planar dominance → fragmentation;
   sfm_stats table; per-episode coverage figure.
4. **Results (b):** shared held-out table (masked + unmasked), held-out grids, 25 × 4
   novel-view grids (best gsplat, wild-gaussians).
5. **Failure cases (c):** arm haze without loss masks (July run), model-boundary frame
   108, goblet ghosting (unmasked variant), large-offset extrapolation holes/floaters,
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

**S2 — Full ZeroNVS on a rented H100:** per-image SDS NeRF distillation as in the paper
(~3 h/image on an A100 per the paper; expect somewhat less on H100 — verify). Run 2–5
references. Budget: check current H100 hourly rates before starting (roughly $2–4/hr at
time of writing) and cap total spend up front. TODO(verify): CUDA 11.8 / torch 2.0.1 /
tiny-cuda-nn build for sm_90.

## 13. Schedule (evenings)

| # | Work |
|---|---|
| 1 | Phase 0 + start Phase 1 (shared DB, exhaustive match, both mappers running) |
| 2 | SfM stats; pick winner. Danny: goblet ranges CSV. Start trainer patch |
| 3 | Trainer patch + mask undistortion; goblet SAM2 masks; held-out/ref selection |
| 4 | Training matrix (gsplat runs ~10 min each; wild-gaussians env build + train) |
| 5 | Eval rewrite + grids; stage 06 rewrite (Danny: `novel_offsets`) |
| 6–7 | Report draft in Overleaf; README/spec updates; email |

## 14. Risks & fallbacks

| Risk | Fallback |
|---|---|
| Tuned COLMAP still fragments | Try init angle 4; then rely on GLOMAP; else report fragmentation and use the best single model |
| GLOMAP install conflicts | Separate env (planned); else build from source; else drop GLOMAP and note it |
| GLOMAP poses corrupted by moving goblet/arm outliers | Compare reprojection error + downstream PSNR (winner rule catches this) |
| Mask/undistortion misalignment | Overlay check on a few undistorted frames before training |
| NerfBaselines custom split unclear | Evaluate wild-gaussians on its own split and label it clearly as not directly comparable |
| wild-gaussians env build fails | Drop it; goblet comparison becomes gsplat arm vs. arm + goblet |
| Time box exceeded | Ship with whatever is finished + baseline; experiment goes in the report as in-progress |

## 15. Doc updates

- Design spec §2: replace "eye-in-hand" with "robot-mounted camera (body/head); video is a
  montage of ~9 episodes with hard cuts".
- Design spec §5 stage 03: sequential → exhaustive + mapper variants; stage 06: orbits →
  per-reference look-at nudges.
- README: new stages/flags, GLOMAP env, checkpoint name, rsync tip.
- `docs/gpu-verification-checklist.md`: add NerfBaselines split + ZeroNVS sm_90 items.
