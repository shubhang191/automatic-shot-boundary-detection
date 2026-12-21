# Research and improvement of the existing shot boundary detection methods

Branch `claude/project-thread-k22v3g`, based on `main` at `bb0c93f`. Work dated 21 December 2026.

Every finding carries one of three labels:

* **[ESTABLISHED]**: a reproducible fact about the code, the artifacts or the data, checked exactly (for example per-video parity with the frozen results).
* **[EXPLORATORY]**: measured out-of-fold on SHOT200 with grouped, nested cross-validation. SHOT200 is the development set and shaped the design of every method here, so none of these numbers is a held-out result.
* **[HYPOTHESIS]**: reasoned from evidence but not tested.

## 0. Summary

1. **[ESTABLISHED]** The toolchain reproduces the frozen benchmark exactly, video by video:
   * the raw AutoShot and both OmniShotCut rows on all 200 videos;
   * the C++, Python-verifier and TinyCut rows on the 191 videos whose frame caches could be fetched.
2. **[ESTABLISHED]** The historical verifier rows are in-sample. Refitting the same model on the same features out-of-fold shows that almost all of the AutoShot verifier gain is optimism:

   | Verifier | In-sample gain | Out-of-fold gain | Interval |
   |---|---|---|---|
   | AutoShot + Python | +0.049 F1 | +0.004 | includes zero for all 10 fold seeds |
   | AutoShot + C++ | +0.028 | +0.005 | |

   So the headline "best method, F1 0.889" is not supported as a generalisation result.
3. **[EXPLORATORY]** Learned verification does work for OmniShotCut. Out-of-fold, its Python verifier adds +0.072 F1 (v1.5) and +0.061 (Preview), and every interval excludes zero. About half of that gain (+0.036) comes from the rescue mechanism and +0.002 from snapping.
4. **[ESTABLISHED]** The evaluation has integrity gaps:
   * The repository's own out-of-fold routine assigns folds by video ID, so the known duplicate pair ends up in different folds.
   * Twelve more groups of SHOT200 videos share footage (30 videos in all).

   **[EXPLORATORY]** Fixing both changes the verifier estimates by at most 0.002 F1.
5. **[EXPLORATORY]** The most promising new method adds frame-difference "rescue" candidates to AutoShot's candidates and verifies them with SBDV2 local features plus AutoShot score features ("B3"):
   * Out-of-fold it reaches F1 0.849, which is +0.014 over raw AutoShot (interval excludes zero in 10 of 10 seeds).
   * That is +0.010 over the existing AutoShot verifier design (interval excludes zero in 3 of 10 seeds).

   It was chosen among about 10 arms after looking at SHOT200, so it must be confirmed on the held-out set. It is frozen in `frozen_candidates/` for that purpose.
6. **[EXPLORATORY]** Two zero-cost decoder settings help a little and are stable across folds:
   * AutoShot hysteresis (0.05/0.30): +0.004, interval above zero for all 10 seeds.
   * TinyCut gap-closing of 3 frames instead of 2: +0.007, 9 of 10 seeds.

   Retuning AutoShot's global threshold, per-video adaptive thresholds and AutoShot+OmniShotCut candidate fusion did not help.
7. **[EXPLORATORY]** Gradual transitions are the main weakness of every method:
   * Gradual recall is 0.59–0.68, against 0.81–0.90 for hard cuts.
   * Dark, low-contrast and few-cut videos are the weakest subgroups.
8. **[EXPLORATORY]** For the planned 100-video held-out test, the pre-registered primary comparison (AutoShot_Python vs AutoShot_Raw) has only about 7% power if the out-of-fold effect is the true one. OmniShotCut v1.5 + Python vs raw has about 100% power.
9. **[ESTABLISHED]** No production file, model, checksum, pin, expected output or test was modified. All work lives in `research/sbd_improvement/`. The existing test suite gives an identical result with and without this folder.

## 1. Scope, data and protection of the application

**What changed.** Only new files under `research/sbd_improvement/` changed. It is isolated in four ways:
* The application never imports it.
* Packaging uses an explicit allowlist, so the folder cannot be packaged.
* Pytest's `testpaths` excludes it.
* `pipeline.py`'s code-identity hash only reads `src/sbd_app` and `third_party`.

`git status` shows only `research/` as new. The repository suite was run on a clean `main` worktree and on this branch in the same Linux container (tables in this section are on the 191 frame-cached videos unless stated otherwise):
* It gives identical results: the same 56 environment-related failures and errors on both, caused by missing torchvision, ffmpeg-python and gradio and by the absent Windows SBDV2 DLL.
* `tests/test_deployment_safety.py` passes 21/21.

Please run the usual Windows suite on the branch before any merge. Because no tracked file changed, it should be unaffected.

**Data.** SHOT200 was copied read-only from the project's Drive and hash-checked against the frozen provenance manifest. It was never committed.
* Experiments that only need detector outputs use all 200 videos (2,516 transitions).
* Experiments that need pixels use 191 videos (2,230 transitions). Nine frame caches exceed the Drive connector's 10 MB download limit: 52251949405, 51910832568, 50790423077, 50777251302, 35460496768, 35087786411, 33338203782, 28251171415, 20915607770. They hold 286 transitions.
* Raw AutoShot is 0.8407 on 200 videos but 0.8354 on these 191, so compare rows only within one table.

**Parity [ESTABLISHED].** The research loader, scorer and replays match the frozen per-video results (`per_video_11_modes_exploratory.csv`) with zero mismatching videos:

| Rows | Videos | Totals (TP/FP/FN) |
|---|---|---|
| AutoShot_Raw | 200 | 2098/377/418 |
| Omni_v15_Raw | 200 | 1960/592/556 |
| Omni_Preview_Raw | 200 | 2018/613/498 |
| AutoShot_CPP | 191 | 1834/187/396 |
| Omni_v15_CPP | 191 | 1701/210/529 |
| Omni_Preview_CPP | 191 | 1747/216/483 |
| AutoShot_Python, Omni_v15_Python, Omni_Preview_Python | 191 | through `verify3` / `verify_omni` with the hash-checked bundles |
| TinyCut_Clean_Raw, TinyCut_Clean_CPP | 191 | |

Other checks:
* TinyCut reproduces `tests/fixtures/tinycut_reference.npz` to 2.0e-8 under torch 2.16.
* The research scorer equals AutoShot's `evaluate_scenes` on 1,200 random cases (`tests/test_scoring.py`).

## 2. Technical audit of the existing methods

### 2.1 How a video becomes shots

1. `video_io.py` normalises the video to constant frame rate (`fps=round=near`) and decodes 48×27 RGB frames.
2. A detector proposes boundaries `(a, b)`, where `a` is the last frame of the old shot and `b` the first frame of the new one. A hard cut has `b = a+1`; a gradual transition has `b > a+1`.
3. `canonical_cuts` sorts the cuts and rejects overlapping ones.
4. Optional verification follows: `raw` (none), `sbdv2` (the C++ verifier) or `legacy_python` (the fitted Python bundles).
5. `shots_from_cuts` turns the kept cuts into shots.

**Detectors.**

* **AutoShot.** It reads 100-frame windows with stride 50 and keeps the centre 50 frames, then applies a sigmoid. The official decoder turns every run of p > 0.296 into one boundary (`predictions_to_scenes`). p[t] peaks at the last frame before a cut: the frame difference d1[t+1] correlates 0.87 with p[t].
* **OmniShotCut Preview (41M) and v1.5 (52.8M).** They output half-open ranges with intra labels (General or a transition type) and inter labels (hard cut, sudden jump, transition, new start). Only "General" ranges count as shots. Ends are made inclusive, and a dropped transition range becomes the gradual gap.
* **Clean TinyCut S (18,433 parameters).**
  * Input: 31 per-frame features. These are 13 difference, histogram, brightness, edge and persistence cues, 4 structural cues, and 14 block-consensus cues over a 3×4 grid.
  * Network: a five-layer dilated 1D CNN (kernels 5,5,5,3,1; dilations 1,2,4,8,1; width 32; 45-frame receptive field).
  * Decoder: runs of p > 0.9, gaps of up to 2 frames closed, runs of up to 2 frames treated as hard cuts.
  * Cost: feature extraction takes 364 ms per 1,000 frames against 9 ms for the network.

**Verifiers.**

* **AutoShot Python verifier** (`verifier_v15_idea12.joblib`). It uses one HistGradientBoosting classifier (150 trees, depth 3) on 43 features: 15 picture/score features, 20 extra picture features and 8 per-video features. There is no TCN part.
  * Candidates are base runs (p > 0.296) plus low runs (0.10–0.296).
  * It keeps p ≥ 0.40, then builds scenes and skips overlaps.
* **OmniShotCut Python verifier** (`omni_verifier_v15.joblib`). It uses the same learner on 40 features, including Omni's label flags.
  * Candidates are Omni's boundaries plus **rescue** candidates: frames where d1 ≥ 0.05 and ≥ 4× the local median (±15 frames), that are a local maximum within ±2 frames and are not within 3 frames of an existing candidate (top 40 per video).
  * Thresholds are 0.35 for Omni candidates and 0.50 for rescue candidates.
  * Hard cuts are then **snapped** to the largest frame difference within ±3 frames if it is 1.5× stronger.
* **C++ SBDV2** (`generic_local.sbdm`, 46,359 bytes). It has 30 local features (from frames a and b plus local windows, 2.4 s look-ahead), 60 boosted trees (1,632 nodes) and τ = 0.40.
  * The model is streamable; rescue, snap and dedupe are off.
  * The engine supports rescue (same rule as the Omni verifier, RAM mode only) and score features, but the shipped model uses neither.

### 2.2 Limitations found

1. **Recall is capped by the candidates [EXPLORATORY, E03].** A verifier can only drop candidates (except Omni's rescue). Share of ground-truth transitions any candidate covers:

   | Candidate source | Coverage | Hard | Gradual |
   |---|---|---|---|
   | AutoShot official decoder | 0.828 | 0.876 | 0.619 |
   | AutoShot runs p > 0.10 (Python verifier) | 0.882 | | |
   | OmniShotCut v1.5 boundaries | 0.789 | | |
   | OmniShotCut v1.5 + rescue | 0.907 | | |
   | AutoShot p > 0.10 + rescue peaks | 0.921 | | |
   | All sources (incl. classic, Preview) | 0.960 | | |

   Of AutoShot's 383 misses, 157 (41%) are gradual transitions. Of the misses, 119 lie under low runs, 88 under rescue peaks and 131 under OmniShotCut boundaries.
2. **Gradual transitions are weak everywhere [EXPLORATORY, E09].** Gradual recall:

   | Method | Gradual recall |
   |---|---|
   | AutoShot | 0.619 |
   | OmniShotCut v1.5 | 0.590 |
   | TinyCut | 0.658 |
   | AutoShot verifier (out-of-fold) | 0.655 |
   | B3 | 0.675 |

   Hard-cut recall is 0.81–0.90.
3. **Training labels are not event-aware [ESTABLISHED].** `sbdv_train._label` marks every candidate that overlaps a real transition as positive, so one event can contribute several positives. Making labels event-aware changed F1 by only +0.0006 to +0.001 [EXPLORATORY].
4. **Detector-agnostic features lose information [EXPLORATORY, E04].**
   * On AutoShot's candidates, the 30 SBDV2 local features alone are 0.007 F1 worse than the 43 Python features (arm A1 vs A0).
   * Adding 6 AutoShot score features recovers part of that (A2).
   * The shipped C++ model has no detector-evidence features.
5. **Duplicate detections around one transition [EXPLORATORY, E05].** Runs that p splits into two produce double cuts. Hysteresis or minimum-shot suppression removes 20–30 false positives on SHOT200.
6. **Fixed decoders and thresholds were chosen on SHOT200 [ESTABLISHED].** Examples are τ 0.40/0.35/0.50, snap 3, rescue ratio 4 and TinyCut's decoder. These are researcher degrees of freedom that out-of-fold refits cannot fully undo.
7. **Frame-count disagreements [ESTABLISHED].** In 11 videos the probability, label and OmniShotCut frame counts differ. These videos score lower: AutoShot raw F1 0.818 vs 0.836 [EXPLORATORY].
8. **Weak subgroups [EXPLORATORY, E09].**

   | Subgroup (lowest tercile) | F1 range across methods |
   |---|---|
   | Dark videos | 0.73–0.79 |
   | Low-contrast videos | 0.69–0.78 |
   | Videos with few cuts | 0.69–0.73 |

   Bright, well-cut videos reach 0.84–0.87.
9. **Compute [ESTABLISHED, measured here on CPU].** All figures are per 1,000 frames and exclude decoding and detector inference:

   | Component | Time |
   |---|---|
   | C++ verify | 1.2 ms |
   | AutoShot Python verifier | 51 ms |
   | OmniShotCut Python verifier | 76 ms |
   | B3 prototype | 49 ms, of which 28 ms is the Python rescue-peak loop |
   | TinyCut | 373 ms |

## 3. Evaluation integrity audit

| Check | Finding | Status |
|---|---|---|
| Grouped by video? | Yes. Both the repository's `cross_validate` and the research code split by video. | ESTABLISHED |
| Duplicates across folds? | **Yes.** `cross_validate` assigns folds by a random permutation of video IDs. With its default seed the exact duplicate pair 29015928124 = 29021603968 lands in two folds. `sbdlab.stats.group_folds` keeps groups together (tested). | ESTABLISHED |
| Shared source footage? | **Yes, 13 groups / 30 videos.** Every-5th-frame signatures match near-identically across videos: re-edits of the same game advertisements, the same presenter and set, and common intros. Up to 55% of one video's sampled frames match. The groups are in `results/e07_shared_footage_groups.json` and were confirmed visually. | ESTABLISHED (that frames match); sources inferred |
| Effect of grouping by source | AutoShot+Python goes from +0.0042 to +0.0048. OmniShotCut v1.5+Python goes from +0.0720 to +0.0697. Conclusions unchanged (E08). | EXPLORATORY |
| Thresholds from training data only? | Yes in `cross_validate` (inner 3-fold on training videos) and in all research code. The shipped τ values were chosen on SHOT200. Using them inside out-of-fold refits changes F1 by <0.001–0.002 (E02). | ESTABLISHED |
| Zero-proposal videos included? | Yes. `counts_by_item` scores every video, and the research code asserts TP+FN = number of real transitions for every video in every run. | ESTABLISHED |
| All ground-truth transitions counted? | Yes within each table: 2,516 for 200 videos, 2,230 for 191. Tables computed on 191 videos are not comparable to the 200-video rows. | ESTABLISHED |
| Confidence intervals | `boot_diff` is a paired percentile bootstrap over videos with one seed and a fixed fold split. It ignores fold-split and retraining variance. Over 10 fold seeds, the AutoShot+C++ gain ranges from +0.0028 to +0.0065 and its interval excludes zero in only 4 of 10 seeds. Near-zero verdicts depend on the seed. Intervals on in-sample rows (the frozen bootstrap CSV) describe the replay only, not generalisation. | ESTABLISHED |
| In-sample vs out-of-fold | See the table below. | ESTABLISHED (in-sample status), EXPLORATORY (OOF values) |

**In-sample vs honest out-of-fold (191 videos).** Out-of-fold numbers use duplicate-aware grouped 5-fold CV with 10 fold seeds. The model and features are the same as the shipped ones, and thresholds come from training videos only. The intervals are a paired video bootstrap with 5,000 resamples.

| System | Raw F1 | In-sample F1 (shipped model) | Out-of-fold F1, mean [min–max] | In-sample gain | OOF gain (seeds with CI > 0) | Optimism share |
|---|---|---|---|---|---|---|
| AutoShot + Python verifier | 0.8354 | 0.8843 | 0.8395 [0.8360–0.8423] | +0.049 | +0.004 (0/10) | ~91% |
| AutoShot + C++ | 0.8354 | 0.8629 | 0.8399 [0.8382–0.8419] | +0.028 | +0.005 (4/10) | ~83% |
| OmniShotCut v1.5 + Python | 0.7657 | 0.8824 | 0.8377 [0.8326–0.8426] | +0.117 | +0.072 (10/10) | ~38% |
| OmniShotCut Preview + Python | 0.7776 | 0.8750 | 0.8389 [0.8334–0.8453] | +0.097 | +0.061 (10/10) | ~37% |
| OmniShotCut v1.5 + C++ | 0.7657 | 0.8215 | 0.7956 [0.7943–0.7979] | +0.056 | +0.030 (10/10) | ~46% |
| TinyCut + C++ | 0.8295 | 0.8542 | 0.8402 [0.8383–0.8429] | +0.025 | +0.011 (10/10) | ~57% |
| Classic frame difference + C++ | 0.7466 | 0.7873 | 0.7661 [0.7642–0.7680] | +0.041 | +0.020 (10/10) | ~52% |

Notes:
* The repository's own routine, unchanged (seed 0), gives AutoShot+C++ +0.0072 [+0.0004, +0.0139] and OmniShotCut+C++ +0.031. This agrees with `third_party/sbdv2/RESULTS.md` on 200 videos (+0.0042 and +0.031).
* Out-of-fold models train on about 80% of the videos, so they slightly understate a model fitted on all of them.
* The Python bundles' original training recipe is not in the repository. A refit on these 191 videos scores 0.8756 in-sample against the bundle's 0.8843. The optimism shares are therefore approximate.

## 4. Experiments

All experiments are in `experiments/` and their tables are in `results/`.

### E03 Recall ceilings [EXPLORATORY]
See section 2.2, item 1. The cheapest large gain in coverage comes from frame-difference rescue peaks: +3.9 points of coverage for +529 candidates. OmniShotCut boundaries give +3.4 points but cost a 52.8M-parameter model.

### E04 / E04b Candidates, features and fusion for AutoShot [EXPLORATORY]
All arms share the same setup:
* the same learner (a clone of the shipped HistGradientBoosting settings);
* the same 10 duplicate-aware fold seeds;
* nested threshold choice.

Arm E04 "C1" adds OmniShotCut v1.5 boundaries, merged within 2 frames and with agreement and label features.

| Arm | Candidates | Features | F1 mean [min–max] | P / R | vs raw (CI > 0) | vs A0 (CI > 0) |
|---|---|---|---|---|---|---|
| A0 existing design, refit | AutoShot p > 0.10 (2,618) | 43 Python | 0.8395 [0.8360–0.8423] | 0.842 / 0.837 | +0.004 (0/10) | — |
| A1 | same | 30 C++ local | 0.8326 | 0.824 / 0.841 | −0.003 (0/10) | −0.007 (3/10 below) |
| A2 | same | C++ + 6 score | 0.8366 | 0.831 / 0.842 | +0.001 (0/10) | −0.003 |
| A3 | same | Python + C++ + score | 0.8392 | 0.838 / 0.841 | +0.004 (1/10) | −0.000 |
| B1 | + rescue peaks (2,979) | C++ + score + source flags | 0.8484 [0.8456–0.8533] | 0.849 / 0.848 | +0.013 (8/10) | +0.009 (2/10) |
| B2 | same | B1 + 43 Python | 0.8487 | 0.855 / 0.843 | +0.013 (8/10) | +0.009 (5/10) |
| **B3** | same | B1, event-aware labels | **0.8490 [0.8468–0.8536]** | 0.853 / 0.845 | **+0.014 (10/10)** | **+0.010 (3/10)** |
| C1 | + OmniShotCut v1.5 (3,051) | B1 + agreement/labels | 0.8449 | 0.853 / 0.837 | +0.010 (3/10) | +0.005 (1/10) |
| C2 | same | C1, event-aware labels | 0.8459 | 0.855 / 0.837 | +0.011 (7/10) | +0.006 (1/10) |

Rescue candidates kept by B3 per run are about 71, of which about 37 are real cuts. Adding detections at about 50% precision raises F1 because they are above F1/2. B3 nevertheless has both higher precision and higher recall than A0, because its threshold and features also change.

**Verdict:** rescue candidates are the useful ingredient. AutoShot+OmniShotCut fusion is worse than rescue alone and much more expensive, which agrees with the earlier negative wave-2 fusion result. B3 was picked after seeing these results among about 10 arms, so its +0.010 over A0 carries selection optimism of roughly the size of the arm-to-arm spread (about 0.003–0.005) and needs held-out confirmation.

### E05 AutoShot decoders, nested CV over 200 videos [EXPLORATORY]
The official decoder scores F1 0.8407 (2098/377/418). Parameters were chosen on training videos in each of 50 folds.

| Decoder | OOF F1 | Δ (seeds with CI > 0) | Notes |
|---|---|---|---|
| Global threshold re-chosen | 0.8395 | −0.001 (0/10) | 0.30 chosen 45/50 times; 0.296 is already optimal |
| **Hysteresis lo/hi** | **0.8448** | **+0.004 (10/10)** | (0.05, 0.30) chosen in 50/50 folds; FP 377→357, TP +3; boundary widths p95 = 2 frames, so the gain is not from looser localisation |
| Peak picking | 0.8428 | +0.002 (0/10) | |
| Per-video adaptive threshold | 0.8375 | −0.003 (0/10, 2/10 below) | |
| Minimum shot length | 0.8441 | +0.003 (8/10) | m = 4 chosen 44/50 times; FP −31, TP −8 |

### E06 TinyCut [EXPLORATORY]
* Parity is exact for TinyCut raw and +C++ (0 mismatching videos).
* Re-choosing the decoder with the library's own `tune_decoder` grid on training folds selects `close = 3` (instead of 2) in 49 of 50 folds. That gives F1 0.8361 vs 0.8295 (+0.007, 9/10 seeds), at no extra compute.
* TinyCut + C++ is +0.025 in-sample but +0.011 out-of-fold (10/10 seeds).
* TinyCut's training data and the choice of its epoch and decoder are not documented in the repository, so even TinyCut_Raw is not a held-out result.

### E02 OmniShotCut verifier ablations [EXPLORATORY]
Out-of-fold F1 for OmniShotCut v1.5:

| Variant | F1 |
|---|---|
| Full verifier | 0.8377 |
| Without snap | 0.8358 |
| Without rescue | 0.8020 |
| Raw | 0.7657 |

Rescue is about half of the verifier's value. Snap adds +0.002, which is small because the 2-frame tolerance already absorbs most offsets.

### E07 / E08 Shared footage [ESTABLISHED / EXPLORATORY]
See section 3.

### E09 Subgroups [EXPLORATORY]
Seed 0, out-of-fold. B3's gain over raw AutoShot concentrates in five subgroups:

| Subgroup | Δ F1 |
|---|---|
| Short videos | +0.037 |
| Mid-motion videos | +0.026 |
| Bright videos | +0.024 |
| Dense-cut videos | +0.019 |
| Videos with gradual transitions | +0.016 |

It shows no gain in dark videos (+0.001), few-cut videos (−0.002), high-motion videos (−0.004) or long videos (−0.003). Subgroups hold 63–64 videos each, so these are descriptive only.

### E10 Power of the planned held-out test [EXPLORATORY]
This simulates N new videos that resemble SHOT200, with the out-of-fold effect taken as the true effect and the pre-registered paired bootstrap applied.

| Comparison | Power at N = 50 | 100 | 150 | 200 | 300 |
|---|---|---|---|---|---|
| AutoShot_Python vs AutoShot_Raw (planned primary) | 7% | 7% | 7% | 8% | 11% |
| OmniShotCut v1.5 Python vs Raw | 100% | 100% | 100% | 100% | 100% |
| B3 vs AutoShot_Raw | 24% | 34% | 51% | 61% | 79% |
| B3 vs AutoShot_Python | 18% | 27% | 41% | 50% | 66% |
| AutoShot hysteresis vs official decoder | 46% | 76% | 92% | 97% | 100% |

## 5. Ranked improvement opportunities

These are ranked by research value, then difficulty and risk.

| # | Opportunity | Evidence | Value | Difficulty | Risk |
|---|---|---|---|---|---|
| 1 | Re-base every accuracy claim on out-of-fold numbers; keep in-sample rows only as replay checks | Section 3 | Very high | Low | None |
| 2 | Rescue candidates for AutoShot (B3) | E03, E04, E04b | High | Medium | Medium (selection optimism) |
| 3 | Present the OmniShotCut verifier (with rescue) as the evidence that learned verification works | E02 | High | Low | Low |
| 4 | Gradual-transition candidates and verification | E03, E09 | High | High | Medium |
| 5 | Zero-cost decoder settings (AutoShot hysteresis, TinyCut close = 3) | E05, E06 | Medium | Very low | Low |
| 6 | Detector-evidence features in SBDV2 models | E04 A0–A3 | Medium | Medium | Low |
| 7 | C++ port of the rescue path | Timing, engine code | Medium (engineering) | Medium | Low |
| 8 | Robustness for dark, low-contrast and few-cut videos | E09 | Medium | Medium | Medium |
| 9 | Event-aware training labels | E04 | Low | Low | Low |
| ✗ | Not recommended: AutoShot+OmniShotCut fusion, per-video adaptive thresholds, re-tuning AutoShot's global threshold, SBDV2 local features alone for AutoShot | E04, E05 | — | — | — |

**1. Out-of-fold re-baselining.**
* *Limitation:* the leaderboard mixes in-sample replays with independent-looking numbers.
* *Why it fixes it:* out-of-fold refits of the same models give the honest development estimate.
* *Affects:* reporting only.
* *Trade-off:* the AutoShot verifier claim mostly disappears.
* *Evaluation:* already done here; extend to all 11 modes (Preview + C++ is missing) with ≥ 10 fold seeds.

**2. Rescue candidates for AutoShot.**
* *Limitation:* the AutoShot verifier cannot recover cuts AutoShot never proposed (coverage 0.882).
* *Why it fixes it:* abrupt picture jumps that AutoShot under-scores are cheap to find, and the verifier filters them. The coverage ceiling rises to 0.921.
* *Affects:* candidate generation and the verifier.
* *Trade-offs:* about +0.010 F1 over the existing design out-of-fold. The cost equals the Python verifier's (49 vs 51 ms per 1,000 frames). It is not streamable as written, because rescue uses a ±15-frame median; that needs only 15 frames of look-ahead.
* *Evaluation:* the frozen model in `frozen_candidates/` gets one held-out run. About 250–300 videos would give 80% power against raw AutoShot.

**3. OmniShotCut verifier as the showcase.**
* *Limitation:* the report highlights the AutoShot verifier, whose gain does not survive.
* *Why it fixes it:* the OmniShotCut verifier's gain is large and robust out-of-fold, and its rescue path is an actual algorithmic contribution.
* *Affects:* reporting, and the held-out protocol (add it as a confirmatory comparison).
* *Trade-off:* none.
* *Evaluation:* held-out paired comparison, about 100% power.

**4. Gradual transitions.**
* *Limitation:* gradual recall is about 0.6 for every detector and covers 41% of AutoShot's misses.
* *Why it could fix it:* a dedicated generator (long-window histogram distance, brightness ramps for fades, dissolve linearity tests) plus verification of the transition span. **[HYPOTHESIS]**
* *Affects:* candidates and verifier.
* *Trade-off:* more candidates and false positives on motion.
* *Evaluation:* gradual recall at fixed precision, by event. Needs more gradual examples: the trailer corpus for development, the held-out set for testing.

**5. Decoder settings.**
* *Limitation:* double cuts (AutoShot) and over-split runs (TinyCut).
* *Fix:* hysteresis 0.05/0.30 for AutoShot; gap-closing of 3 frames for TinyCut.
* *Affects:* decoders only.
* *Trade-off:* none in compute; +0.004 / +0.007 F1.
* *Evaluation:* frozen in `frozen_candidates/MANIFEST.json`, then held-out. The hysteresis test has 76% power at 100 videos.
* *Production:* only as new optional settings, never by changing the official decoder.

**6. Detector-evidence features in SBDV2.**
* *Limitation:* the detector-agnostic model ignores the detector's own confidence.
* *Fix:* the engine already has slots for score features (p_at, p_near, as_p_*).
* *Affects:* the C++ model.
* *Trade-off:* a model per detector family instead of one generic model.
* *Evaluation:* grouped out-of-fold as in E01, then held-out.

**7. C++ rescue.**
* *Limitation:* the B3 prototype runs at Python speed.
* *Fix:* the engine already implements the same rescue rule (`add_rescue`, RAM mode). A model trained with rescue on, plus score features, would run at about C++ cost. **[HYPOTHESIS]**
* *Evaluation:* per-video parity between the C++ and Python paths, then accuracy as in item 2.

**8. Robustness.**
* *Limitation:* dark, low-contrast and few-cut videos score 0.05–0.15 lower.
* *Fix:* brightness- and contrast-normalised picture features, and per-video normalisation of the frame difference used by rescue. **[HYPOTHESIS]** Note that per-video adaptive thresholding of AutoShot itself did not help (E05).
* *Evaluation:* pre-registered subgroup analysis on held-out, reported descriptively.

**9. Event-aware labels.** Small (+0.001), but cheap hygiene for every future verifier.

**TinyCut without more compute.** Its cost is 97% feature extraction, so speed work belongs in `struct_features` and `consensus`, not the network. The decoder change (item 5) is free. TinyCut + C++ is a genuine but modest out-of-fold gain (+0.011).

## 6. Held-out evaluation support

**Tools** (`heldout_tools/`). They only read label, prediction and model files; none runs a detector:
* `labels.py`: label schema in the SHOT200 convention (zero-based inclusive scenes, optional `ignore` spans), with a validator.
* `agreement.py`: annotator A vs B with the official scorer, F1, hard/gradual agreement, and an adjudication worksheet listing every "only A", "only B" or "position differs" item.
* `seal.py`: SHA-256 seal of the adjudicated labels, the intake report, the protocol and every frozen model file. It never overwrites, and `verify` refuses on any change.
* `evaluate_sealed.py`: scores prediction files once, after verifying the seal. It applies ignore spans symmetrically and uses source-grouped bootstrap, the pre-registered comparisons, hard/gradual recall and a per-video table. It refuses missing predictions.
* `example_protocol.json`: an example protocol only.

**Recommendations for the protocol** (the plan in `heldout_plan/` belongs to the held-out thread; nothing there was edited):
1. Keep AutoShot_Python vs AutoShot_Raw if it is already the pre-registered primary comparison, but state now that the development evidence predicts a gain near zero (power about 7%). An inconclusive result is the expected outcome, not a failed test.
2. Add OmniShotCut v1.5 Python vs Raw as a confirmatory comparison (about 100% power at 50 videos), with a multiplicity rule stated in advance.
3. If the new ideas are to be tested, list B3, AutoShot hysteresis and TinyCut close = 3 as exploratory arms with their frozen hashes from `frozen_candidates/MANIFEST.json`. They must not be retrained or adjusted after labelling starts.
4. Put clips from the same source into `source_groups`. Add the 13 SHOT200 footage groups to the disjointness check list.
5. No detector, verifier or prototype here has been run on any new video.

## 7. What can and cannot be claimed

* **Established:**
  * The parity of every replay (section 1).
  * The verifier rows in the 11-mode table are in-sample.
  * The repository's CV can split duplicates.
  * SHOT200 contains footage-sharing groups.
  * No production component was changed.
* **Exploratory (development-set, out-of-fold):**
  * The out-of-fold verifier gains in section 3.
  * The OmniShotCut verifier and rescue gains.
  * B3, the decoder settings, the subgroup pattern and the power estimates.
* **Hypotheses:** items 4, 7 and 8 in section 5, and the C++ speed of a rescue model.
* **Not claimable:** any held-out or state-of-the-art result, or "AutoShot + Python verifier generalises better than AutoShot".

## 8. Roadmap

1. **Now (no production change):**
   * Update the report text and tables to the out-of-fold numbers.
   * Move the in-sample rows to a "replay" appendix.
   * Feed the power analysis and recommendations into the held-out protocol before it is committed.
2. **Before held-out labelling is sealed:**
   * Decide which exploratory arms to test.
   * Record their hashes (already frozen here) in the protocol.
   * Complete the out-of-fold table for Preview + C++.
3. **Held-out run:** one frozen run with the tools in `heldout_tools/`; report everything.
4. **After the held-out run, only if B3 or the decoder settings are confirmed:**
   * Add them as new optional modes with new model files, new hashes, new tests and new documentation.
   * Never alter the existing frozen modes or their expected outputs.
   * Port the rescue path to the C++ engine.
5. **Research contribution:**
   * A study of gradual transitions (candidate generation plus span verification) developed on the trailer corpus and tested on the held-out set.
   * A careful write-up of in-sample vs out-of-fold optimism in learned post-verification, which is itself a useful, honest contribution.
