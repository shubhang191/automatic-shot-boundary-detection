# Research Round 2: PERSIST, gradual transitions and optical flow for shot boundary detection

Second research report for the Automatic Shot Boundary Detection project (round 1:
`research/sbd_improvement/REPORT.md`). All results are out-of-fold on the SHOT200 development videos. The study plan,
`PREREGISTRATION.md`, was fixed and pushed before any Round 2 result existed. Labels used below: **[PRIMARY]**
pre-registered primary test, **[SECONDARY]** pre-registered secondary analysis, **[POST HOC]** written after seeing
results, **[EXPLORATORY]** never used for claims.

## 0. Summary

1. **[PRIMARY] None of the five pre-registered primary hypotheses is a demonstrated improvement over B3.** The rule
   was Holm p < 0.05, an interval above zero and at least 8 of 10 repetitions positive.

   | Primary test | ΔF1 or Δ recall vs B3 [95% CI] | Holm p |
   |---|---|---|
   | P1 PERSIST features | +0.0001 [−0.0040, +0.0041] | 0.96 |
   | P2 PERSIST proposals | −0.0047 [−0.0114, +0.0018] | 0.41 |
   | P3 optical-flow features | +0.0040 [−0.0003, +0.0091] | 0.41 |
   | P4 gradual features, F1 | +0.0046 [+0.0002, +0.0094] | 0.23 |
   | P5 gradual features, gradual recall | +0.016 [−0.003, +0.038] | 0.41 |

   The reference is the B3 recipe out-of-fold: F1 0.8470, with 10 repetitions of source-grouped nested CV on 191
   videos.
2. **Direction 1, PERSIST.**
   * **As a detector** on our 48x27 frame caches it is clearly weaker than AutoShot:
     * F1 0.723 at its published threshold;
     * 0.790 with an out-of-fold threshold;
     * AutoShot Raw: 0.835.
   * **Inside verification it adds nothing.** B3 + PERSIST features: +0.0001. OmniShotCut + PERSIST: −0.0026.
   * **Its proposals add nothing either.**
     * Adding PERSIST runs to B3's candidates lowered F1. The cause is a merge artifact (diagnosed post hoc).
     * **[POST HOC]** Adding them without that artifact (PH1) brings the effect to zero, not above it.
     * Using PERSIST *instead of* AutoShot reaches AutoShot Raw's F1, but not B3's.
   * Its one relative strength is gradual transitions: gradual recall 0.742 at its out-of-fold threshold, against
     0.619 for AutoShot.
   * **Verdict: do not integrate.**
3. **Direction 3, optical flow.**
   * Cheap Farnebäck features on the 48x27 frames carry information that B3's alignment and difference features
     lack: candidate-level log-loss −0.014 [−0.028, −0.004] and AUC +0.007 [+0.002, +0.014] **[SECONDARY]**.
   * That does not become a demonstrated scene-level gain (P3).
   * It does not come from removing camera-motion false positives, as hypothesised.
4. **Direction 2, gradual transitions.**
   * Long-window histogram, fade and dissolve features give the most consistent single gain:
     * +0.0046 F1, 9/10 repetitions;
     * candidate-level fit improved;
     * the fade and dissolve features cannot be predicted from B3's features.
   * The gain fails Holm correction (P4), and gradual recall is +0.016, not significant (P5).
   * Long-window candidates raise the gradual-transition candidate ceiling from 0.811 to 0.867, but the verifier
     does not convert that into recall.
5. **[SECONDARY] Start/end interval prediction (X6) works.** With B3's decisions held fixed, learned start and end
   offsets more than double the overlap with true gradual transitions:
   * mean IoU 0.115 → 0.297, +0.18 [+0.15, +0.22];
   * IoU ≥ 0.5 from 12% to 32%;
   * a small F1 gain, +0.003, **under both label sets**.

   Today, three-quarters of the gradual transitions the point detectors find are reported as single cuts.
6. **[SECONDARY] The two expert annotations of SHOT200 agree only at F1 0.79.** TransVLM's independent re-annotation
   of the same videos misses about 30% of SHOT's transitions. Under that second label set:
   * B3's round-1 advantage over raw AutoShot disappears: −0.008 [−0.020, +0.002], against +0.012 on SHOT labels;
   * method rankings agree only weakly: Kendall τ 0.29.

   Differences of 0.005–0.01 F1 on SHOT200 largely measure agreement with SHOT's labelling conventions.
7. **[SECONDARY] B3 beats OmniShotCut + Python verifier out-of-fold** by +0.012 F1 [+0.001, +0.022] on SHOT labels.
   This does not hold on TransVLM's labels: +0.003 for OmniShotCut [−0.008, +0.015].
8. **Recommendation** (section 9):
   * The strongest next contribution is a label-noise audit: adjudicate the disputed events using TransVLM's
     re-annotation to build consensus labels and ignore spans.
   * After that comes segment output for gradual transitions (span prediction plus fade/dissolve evidence), frozen as
     a separate post-processor and tested on the held-out set.
   * PERSIST should not be integrated in this form.
9. **Protection rules were kept.**
   * The 100-video held-out collection was not opened.
   * The frozen B3 artifact's SHA-256 was unchanged before and after every script.
   * No production file, model, checksum, test or dependency pin was modified.
   * All code is in `research/sbd_round2/`, and all hashes are in `results/MANIFEST.json`.

## 1. Literature review and technical comparison

### 1.1 PERSIST: persistent-state discrimination (Lin et al., BMVC 2026)

Source: arXiv 2608.29287 and github.com/linty5/PERSIST at v1.2.0 (commit 1e41eae), Apache-2.0. Read in full: the
package (`src/persist_sbd`), its inference path and the TRCS head (`nets/sbd_slowfast_siren_trcs_head.py`).

**Problem it addresses.** A large frame-to-frame change is not enough to declare a new shot. Flashes, flicker, fast
camera motion and occlusions produce the same local evidence as a cut, but the scene *returns* afterwards. PERSIST's
claim is that the right criterion is whether the change persists.

**How it works.**
* Input: 27x48 RGB frames. The package decodes a video, resizes the short side to 128, centre-crops 112x112 and lets
  the backbone resize the crop to 27x48. Inference uses 64-frame windows, stride 16, keeping the central 16 frames.
* Backbone: a TransNetV2-derived dual-rate (slow/fast) 3D CNN.
* Heads:
  * a base boundary head gives a per-frame probability `p_mix`;
  * start and end heads give boundary evidence `ev` (their maximum, max-pooled over 9 frames);
  * a FiLM-conditioned SIREN models a continuous latent trajectory `phi(t)` of the clip from slow-pathway features.
* TRCS gates, all per frame:
  * **return**: the largest cosine similarity between `phi(t-d)` and `phi(t+d)` over offsets `d` = 4, 8 and 12
    frames, passed through a sigmoid at 0.6. High means the latent state comes back to where it was, so the change
    was transient.
  * **innovation** (`trcs_innov`, "transient" here): observed feature change that the latent trajectory does not
    explain, `relu(|du| - |dphi|)`, sigmoid at 0.05.
  * **change**: strong local boundary evidence, `ev` above 0.6.
  * **joint** artifact gate: the product of the three.
* The joint gate, scaled by 0.4, is subtracted from the boundary evidence. The final probability is
  `p = p_mix * ((1 - beta) + beta * ev)`.
* Model size and training: 13.2M parameters (53 MB), trained on ClipShots. Three seeds (11, 1, 21) are released; the
  default is seed 11.

**Published results.** F1 at a shared threshold of 0.5:

| Benchmark | PERSIST | TransNetV2 |
|---|---|---|
| ClipShots | 0.8023 | 0.7793 |
| BBC | 0.9700 | 0.9611 |
| AutoShot (SHOT test, 200 videos) | 0.7953 | 0.7993 |
| HIST-GST12 | 0.9264 | 0.9204 |

On the SHOT test set, which is our SHOT200, PERSIST is *not* better than TransNetV2. AutoShot, which was trained on
SHOT's training split, is stronger there: our raw AutoShot reaches F1 0.835 on the 191 cached videos.

**Relevance to this project.** PERSIST's gates are explicit per-frame measurements of "transient versus persistent"
change. Our verifiers have no such signal. That makes them natural candidate features for B3 (Direction 1). A
13.2M-parameter network also runs on a CPU, which TransVLM does not.

### 1.2 TransVLM: shot transition detection as segments (Chen et al., ECCV 2026)

Source: arXiv 2604.27975, chence17.github.io/TransVLM and github.com/heygen-com/TransVLM at commit 21cf65a,
Apache-2.0 (labels CC BY 4.0). Read: README, benchmark documentation, the evaluation package (`evaluation/`, installed
unchanged as `transvlm_eval` 1.0.0), the data engine and the project page.

**Problem it addresses.** Point-based shot boundary detection (SBD) treats a dissolve or wipe as one ambiguous point,
and the shots built from those points are corrupted by transition frames. TransVLM formalises shot transition
detection (STD): detect each transition as a continuous segment with a start and an end.

**How it works.**
* Model: Qwen3-VL-4B-Instruct fine-tuned on 10-second windows (9-second stride). It outputs transition segments as
  JSON timestamps.
* Motion prior: optical flow from NeuFlow v2 is concatenated with RGB as a 6-channel input at the visual encoder. This
  adds no visual tokens to the language model.
* Training data: a data engine synthesises transitions (59 FFmpeg effects) between clean shots. The shots are mined
  by majority agreement of PySceneDetect, TransNetV2 and AutoShot.

**Benchmark and metrics.**
* Six public subsets in interval format. `autoshot_test` is an expert re-annotation of the same 200 SHOT test videos
  we use: 2,100 raw intervals. The paper counts 2,065 transitions: 1,008 cuts (< 0.1 s), 1,004 "normal"
  (0.1–1 s) and 53 long (> 1 s).
* The scorer expands every segment by a tolerance (11 steps from 0 to 0.5 s), merges overlaps (NMS) and matches
  segments many-to-many. It reports:
  * case-level (segment) F1;
  * time-level (frame) F1;
  * mean absolute boundary error (mABE);
  * the mean of each over the tolerance sweep ("ttmean").
* The authors' own failure analysis (public data): normal-length transitions are hardest (segment F1 0.591), and cuts
  are usually found but localised about one frame off.

**What can and cannot be transferred.** The model itself needs a CUDA GPU and a 4B-parameter VLM, so it cannot run
in this environment and is far outside the application's CPU budget. Three ideas transfer cheaply:
1. the segment formulation and its evaluation;
2. flow as an explicit motion prior;
3. evidence from a long temporal context rather than adjacent frames.

The re-annotation is also a second, independent label set for the same videos. That lets us measure label noise,
which no earlier round could do.

### 1.3 Classical gradual-transition and motion cues used in Direction 2 and 3

| Cue | Idea | Reference |
|---|---|---|
| Long-window histogram change | Compare colour histograms several frames apart to see changes that are small per frame but large in total | twin-comparison (Zhang, Kankanhalli and Smoliar, 1993) |
| Fade detection | Luminance moves monotonically towards black or white and back | Lienhart (2001) |
| Dissolve as mixing | During a dissolve a frame is roughly `alpha * shot A + beta * shot B`, and its variance dips | Alattar (1993); Lienhart (2001) |
| Dense optical flow | Global motion explains the change in a pan or zoom, but not across a cut | Farnebäck (2003) |

### 1.4 Technical comparison

| | AutoShot | B3 (round 1) | OmniShotCut v1.5 + verifier | PERSIST v1.2.0 | TransVLM |
|---|---|---|---|---|---|
| Output | per-frame probability | verified transitions | ranges + labels, verified | per-frame probability + 4 gates | segments (start, end) |
| Formulation | point | point (candidate spans) | range | point | segment |
| Training data | SHOT train split | SHOT200 (out-of-fold here) | own data + SHOT200 verifier | ClipShots | synthetic + public |
| Parameters | not measured here | gradient-boosted trees (46 features) | not measured here | 13.2M | about 4B |
| CPU-only here | no (outputs given) | yes | no (outputs given) | yes, 67 fps on 4 threads | no |
| Persistence model | implicit | none | none | explicit (latent trajectory, gates) | implicit (VLM) |
| Motion prior | implicit (3D CNN) | alignment and stability features | implicit | dual-rate 3D CNN | optical flow input |
| Licence | see repository | MIT (this repo) | see repository | Apache-2.0 | Apache-2.0 (labels CC BY 4.0) |

AutoShot and OmniShotCut outputs come from the round-1 frozen archives. Neither model is run in this round.

## 2. Proposed architectures and hypotheses

Every new method is a change to one part of the B3 recipe, so that each comparison isolates one idea. B3 itself is
used as the round-1 recipe refitted out-of-fold, never the frozen artifact.

B3 works in three stages:
1. **Candidates:** AutoShot runs (p > 0.10), plus frame-difference rescue peaks that AutoShot missed.
2. **Features:** 30 SBDV2 local features, 6 AutoShot score features and 10 source flags.
3. **Decision:** a gradient-boosted tree verifier keeps or drops each candidate. Its threshold comes from inner
   cross-validation.

```
frames ──► AutoShot p(t) ──► runs p>0.10 ─┐
       └─► frame-difference peaks ────────┴─► merge ─► [C++ 30 | AutoShot 6 | flags 10] ─► HGB ─► keep ─► scenes
```

### Direction 1: PERSIST

| Arm | Change to B3 | Motivation and hypothesis |
|---|---|---|
| X1 | none: PERSIST alone, thresholded | Baseline. Expected below AutoShot Raw on SHOT200, because AutoShot was trained on SHOT's training split and PERSIST on ClipShots. X1a also checks whether our 48x27 input reproduces PERSIST's published 0.7953. |
| X2a (P1) | + 10 PERSIST features | **H1:** PERSIST's persistence evidence (its probability around the candidate and its return, innovation, change and joint gates) lets the verifier reject transient false positives that B3 keeps, such as flashes and motion, at equal recall. |
| X2b (P2) | + PERSIST runs as extra candidates | **H2:** a detector trained on different data makes different misses, so its proposals add recall that verification can keep. |
| X2c | PERSIST replaces AutoShot (runs + rescue peaks, C++ + PERSIST features) | Tests PERSIST as the proposal generator for B3-style verification. It would remove the dependence on AutoShot. |
| X2d | OmniShotCut verifier + 10 PERSIST features | Same question as H1 for the strongest round-1 system. |

```
X2a: frames ─► PERSIST p(t), gates(t) ─► per-candidate features [p near a..b, return, innovation, change, joint] ─┐
     B3 candidates ─► [C++ 30 | AutoShot 6 | flags 10 | PERSIST 10] ─► HGB ◄──────────────────────────────────────┘
X2b: candidates = AutoShot runs ∪ PERSIST runs (p>0.5 base, p>0.10 low) ∪ rescue peaks, same features + 2 flags
```

### Direction 3: optical flow

**H3:** a flow field tells camera motion apart from a cut better than the existing alignment and difference features
do (`mc_d`, `mc_ratio`, `persist`, `d_wide`, `wide_ratio`, stability, `loc_motion`). A pan is explained by a smooth,
mostly affine field with a small residual; a cut leaves a large residual and an incoherent field.

The 10 features (Farnebäck on 48x27 grey frames, fixed parameters) measure four things:
* the share of the change that motion cannot explain (`fl_res`, `fl_res_abs`);
* forward-backward consistency (`fl_fb`);
* global-motion coherence (`fl_aff_r2`);
* motion magnitude in and around the candidate (`fl_mag`, `fl_ctx_mag`, `fl_ctx_res`, `fl_res_contrast`).

Two more test whether the change persists one frame further (`fl_skip`) and whether motion continues across the
candidate (`fl_cont`).

The tests run from cheapest to most decisive:
1. **X3a**, redundancy: how well the 46 B3 features predict each flow feature.
2. **X3b**, candidate-level log-loss and AUC.
3. **X3c (P3)**, scene-level F1.
4. **X3d**, the false positives in high-motion context.

### Direction 2: gradual transitions

**H4/H5:** B3 sees mainly adjacent-frame evidence. A dissolve or fade changes little per frame but a lot over 8–16
frames. Long-window evidence should therefore raise gradual recall (P5) and F1 (P4) without hurting hard cuts.

The 13 features in X5a cover five kinds of evidence:
* long-window colour-histogram change (4, 8 and 16 frames) and how spread out it is;
* fade through dark or bright, and monotone brightness before and after;
* the variance dip typical of a dissolve;
* how well each frame fits as a mix of the two shots;
* the flow residual across the span and the candidate length.

X5b also adds gradual candidates from a long-window histogram curve D8.

**X6, start/end intervals instead of points.** TransVLM argues that a transition is a segment. X6 keeps B3's
decisions fixed and changes only the reported span of each kept transition:
1. a point;
2. the candidate's native span;
3. a span whose start and end offsets are learned out-of-fold.

It is evaluated with segment metrics (X4), separately from the point scorer.

**X4, segment-level evaluation.** This adds TransVLM's own scorer and frame-interval IoU and boundary errors for
gradual events. It also measures agreement between SHOT's labels and TransVLM's independent re-annotation of the same
videos, and repeats every method against the second label set.

## 3. Experimental implementation

All code is in `research/sbd_round2/`; see its README for the layout and commands. Design decisions that matter for
the validity of the results:

* **One scorer, one fold rule, one learner.**
  * Round-1 `sbdlab` is imported read-only. That supplies the official AutoShot scorer (tolerance 2, ordered
    one-to-one matching), the grouped folds and the nested out-of-fold routine (`cv.oof`).
  * Every B3-style arm is a clone of the same gradient-boosted classifier with the same labels and the same
    threshold rule.
  * The OmniShotCut arms reuse round-1 E02's loop. r03 checks that the probability-keeping copy returns E02's
    per-video counts exactly.
* **Reproduction before novelty.**
  * The B3 recipe's out-of-fold counts for two fold seeds reproduce round 1 exactly: 1910/370/320 and 1880/313/350
    TP/FP/FN, with identical thresholds.
  * The round-2 candidate builder rebuilds B3's candidate list and flags and asserts they equal round 1's, video
    by video.
* **Source-grouped nested CV.** The grouping keeps two kinds of video together:
  * the exact duplicate pair;
  * the 13 footage-sharing groups found in round-1 E07 (30 videos).

  Groups never straddle a fold, a bootstrap resample or a permutation, giving 10 repetitions of grouped 5-fold CV
  with fold seeds 1000–1009. Thresholds come from an inner grouped 3-fold CV on the training videos only.
* **Feature definitions fixed in advance.** Every parameter is in `PREREGISTRATION.md`. The only tuned quantity is
  the decision threshold, inside the inner CV. One clarification was made before any feature was computed on real
  candidates: the affine R² is uncentred (section 10 of the plan).
* **PERSIST input emulation.** The original MP4s are not reachable here; only 48x27 RGB caches of the full frame are.
  * The primary "crop" variant passes each cache frame through PERSIST's own preprocessing: short side 128, centre
    crop 112, then the backbone's resize to 27x48. The network therefore sees its training geometry, but built from
    about 24x24 cache pixels instead of 112x112 decoded pixels.
  * The "full" variant gives the whole 27x48 frame directly.
  * PERSIST runs once per variant with its own sliding windows (64/16/16, `edges="full"`). The paper protocol's
    coverage is reproduced by masking.
* **Protection rules.**
  * No production file, model, checksum, test or pin is touched.
  * The 100-video held-out collection is never opened.
  * Each script checks the frozen B3 artifact's SHA-256 at start and end.
  * Data, frames, labels, model outputs and per-video tables stay outside the repository.
  * `results/MANIFEST.json` records the hash of every input, model, artifact, code file and result.
* **Tests.** 20 unit tests on synthetic data cover the following, plus the helpers used by the experiment scripts:
  * candidate rules and merge parity with round 1;
  * flow on synthetic pans;
  * fade and dissolve features on synthetic transitions;
  * the segment metrics;
  * the paired statistics.

## 4. Out-of-fold results against B3, AutoShot Raw and OmniShotCut Python

### 4.1 Setup and reference methods

The study used the 191 SHOT200 videos with frame caches: 2,230 transitions, of which 1,818 are hard cuts and 412 are
gradual. They fall into 175 source groups.

Every learned arm used the same protocol:
* 10 repetitions of source-grouped 5-fold CV;
* the threshold chosen by inner grouped CV on the training videos;
* counts pooled over the 10 repetitions;
* intervals from a paired source-group bootstrap (5,000 resamples);
* p-values from a paired source-group sign-flip test (10,000 permutations).

All F1 values use the official SHOT200 point scorer unless stated otherwise.

| Id | Method | P | R | F1 (range over 10 reps) | Hard recall | Gradual recall |
|---|---|---|---|---|---|---|
| R0a | AutoShot Raw | 0.8426 | 0.8283 | 0.8354 | 0.876 | 0.619 |
| R0b | B3 recipe, out-of-fold | 0.8485 | 0.8456 | **0.8470** (0.8422–0.8500) | 0.890 | 0.649 |
| R0c | OmniShotCut v1.5 + Python verifier, out-of-fold | 0.8454 | 0.8256 | 0.8354 (0.8313–0.8403) | 0.862 | 0.664 |

* **B3 vs AutoShot Raw:** with source-grouped folds, B3 beats AutoShot Raw by +0.0117 F1 [+0.0011, +0.0222],
  p = 0.035, with all 10 repetitions positive. Round 1 reported +0.014 with duplicate-only grouping.
* **OmniShotCut vs AutoShot Raw:** OmniShotCut's out-of-fold F1 equals round 1's source-grouped figure (0.8354).
* **B3 vs OmniShotCut (new, secondary):** B3 is better than OmniShotCut + Python verifier by +0.0116
  [+0.0010, +0.0219], p = 0.035, 0 of 10 repetitions in OmniShotCut's favour. OmniShotCut's higher gradual recall
  does not make up for its lower hard-cut recall.

### 4.2 Direction 1: PERSIST

**X1, PERSIST as an independent detector** (r02):

| Arm | Decoder / threshold | P | R | F1 | Hard R | Gradual R | vs AutoShot Raw |
|---|---|---|---|---|---|---|---|
| X1a (primary) | paper protocol, 0.5, crop input | 0.8295 | 0.6413 | 0.7233 | 0.672 | 0.507 | −0.112 [−0.141, −0.086] |
| X1b | package decoder, 0.5, crop | 0.8632 | 0.6395 | 0.7347 | 0.673 | 0.493 | −0.101 [−0.131, −0.073] |
| X1c | paper decoder, out-of-fold threshold | 0.7726 | 0.8081 | 0.7899 | 0.823 | **0.742** | −0.045 [−0.063, −0.028] |
| X1d | paper protocol, 0.5, full-frame input | 0.8531 | 0.6695 | 0.7503 | 0.700 | 0.534 | −0.085 [−0.112, −0.061] |
| reference | in-sample best threshold (0.30), crop | | | 0.7986 | | | not a generalisation result |
| published | paper, AutoShot test set, 200 MP4 videos | | | 0.7953 | | | |

* **Fidelity of the 48x27 emulation.**
  * At the published threshold, PERSIST on our cache input reaches only F1 0.723, because recall collapses
    (0.64).
  * The out-of-fold threshold rule picks 0.15–0.35 in all 50 outer folds (0.30 in 18 of them). There it reaches
    0.790, and the in-sample optimum is 0.799, close to the published 0.7953.
  * So the low-resolution input lowers PERSIST's probabilities (miscalibration) much more than its ranking of
    frames.
  * 54 ground-truth transitions fall outside the paper protocol's window coverage (the first 24 frames and the last
    24–39 frames of each video), which X1b avoids.
  * The full-frame variant does better than the crop at the published threshold (0.750 against 0.723), but it
    is still far below AutoShot (−0.085 [−0.112, −0.061]).
* **Compared with AutoShot**, PERSIST is a clearly weaker detector on SHOT200 under every decoder: F1 −0.045 to
  −0.112, and the interval excludes zero each time. That matches the published picture (PERSIST is not better than
  TransNetV2 on this dataset), and AutoShot was trained on SHOT's own training split.
* **Gradual transitions are PERSIST's relative strength.** At its out-of-fold threshold, gradual recall is 0.742
  against AutoShot's 0.619. Its runs also cover more gradual events as candidates (0.845 against 0.811 for B3's
  candidates; section 4.4).

**X2, PERSIST inside verification** (r03; differences against B3 unless stated):

| Arm | F1 | ΔF1 [95% CI] | p | Reps > 0 | FP rejection vs B3 | Recall change | Gradual recall change |
|---|---|---|---|---|---|---|---|
| X2a B3 + PERSIST features (P1) | 0.8471 | +0.0001 [−0.0040, +0.0041] | 0.96 | 6/10 | −1.5% | +0.0018 | +0.008 [−0.006, +0.023] |
| X2b B3 ∪ PERSIST runs (P2) | 0.8424 | −0.0047 [−0.0114, +0.0018] | 0.17 | 0/10 | +4.5% | −0.0130 | +0.020 [−0.010, +0.050] |
| X2c PERSIST runs + rescue (replaces AutoShot) | 0.8393 | −0.0077 [−0.0191, +0.0034] | 0.18 | 0/10 | −0.6% | −0.0126 | +0.055 [−0.014, +0.120] |
| X2d OmniShotCut verifier + PERSIST (vs R0c) | 0.8328 | −0.0026 [−0.0065, +0.0014] | 0.21 | 2/10 | +1.7% | −0.0062 | −0.011 [−0.025, +0.004] |
| S2a X2a with full-frame PERSIST (sensitivity) | 0.8465 | −0.0005 [−0.0045, +0.0033] | 0.82 | 4/10 | +3.4% | −0.0046 | +0.002 [−0.014, +0.019] |
| PH1 B3 ∪ PERSIST runs, no chaining (post hoc) | 0.8469 | −0.0001 [−0.0048, +0.0043] | 0.97 | 6/10 | +5.3% | −0.0061 | −0.005 |

* **H1 is not supported.** PERSIST's features change neither the scene-level result nor the candidate-level fit:
  * log-loss 0.3465 vs 0.3475, Δ −0.0010 [−0.0075, +0.0058];
  * AUC 0.9123 vs 0.9117, Δ +0.0006 [−0.0028, +0.0041].

  They do not reduce false positives. Of B3's high-motion false positives, X2a removes 14%, but it adds as many of
  its own. Nine of the ten PERSIST features are 50–78% predictable from B3's own 46 features (out-of-fold R²). Only
  the innovation ("transient") gate is new information (R² 0.08), and the verifier does not turn it into better
  decisions.
* **H2 is not supported.**
  * Adding PERSIST's runs as candidates lowered F1 in all 10 repetitions.
  * Post hoc diagnosis: under the pre-registered merge rule, PERSIST runs chain neighbouring B3 candidates into one
    event. 362 of B3's 2,979 candidates changed span or disappeared, and candidate recall of hard cuts fell from
    0.937 to 0.926 even though there were more candidates.
  * The post hoc repair PH1 adds 388 PERSIST-only candidates without touching B3's own. It removes the loss but
    gains nothing (−0.0001).
  * So PERSIST's proposals add no recall that verification can keep.
* **PERSIST as the proposal generator (X2c).** It recovers more gradual transitions (+0.055 gradual recall) but loses
  hard cuts (−0.028 hard recall). F1 is 0.839, which is AutoShot Raw's level (+0.004 [−0.011, +0.018]) without
  using AutoShot. This is the one PERSIST result of practical interest: an AutoShot-free, CPU-only pipeline that
  matches raw AutoShot. It does not improve on B3.
* **OmniShotCut + PERSIST (X2d)** is not better than OmniShotCut alone.
* **Full-frame PERSIST features (S2a)** change nothing either: −0.0005 [−0.0045, +0.0033]; candidate log-loss
  +0.0025 [−0.0051, +0.0105]. The null result for H1 does not depend on the input variant.
* **Inside the exploratory "B3-all" (E1)**, PERSIST contributes nothing. E1 and PH2, which is E1 without PERSIST,
  do not differ: +0.0001 [−0.0026, +0.0026].

### 4.3 Direction 3: optical flow

**X3a: does flow add information?** This was tested as out-of-fold R² of each flow feature, predicted from B3's 46
features:

| Feature | R² | | Feature | R² |
|---|---|---|---|---|
| `fl_res_abs` | 0.97 (redundant) | | `fl_fb` | 0.37 |
| `fl_ctx_res` | 0.76 | | `fl_skip` | 0.33 |
| `fl_res_contrast` | 0.71 | | `fl_aff_r2` | 0.27 |
| `fl_mag` | 0.62 | | `fl_cont` | 0.03 (new) |
| `fl_res` | 0.59 | | `fl_ctx_mag` | 0.49 |

Global-motion coherence, motion continuity, forward-backward consistency and persistence one frame further are
mostly *not* contained in the existing alignment and difference features. The residual magnitude is.

**X3b, candidate level.** The test uses identical candidates, 29,790 candidate × repetition rows and a source-group
bootstrap:
* log-loss 0.3338 vs 0.3475, Δ −0.0138 [−0.0275, −0.0035];
* AUC 0.9190 vs 0.9117, Δ +0.0073 [+0.0019, +0.0143].

**H3 is supported at the candidate level:** flow improves the verifier's probabilities beyond the existing
alignment and difference features.

**X3c, scene level (P3).**
* F1 0.8510, ΔF1 +0.0040 [−0.0003, +0.0091], p = 0.10 (Holm 0.41), positive in 9/10 repetitions.
* 4.3% of B3's false positives are rejected, and recall rises by +0.002.
* Per video: 69 wins, 39 ties and 79 losses, so the gain is concentrated in a minority of videos.
* **Verdict: no demonstrated improvement.**

**X3d, high-motion false positives.** "High motion" is the top tercile of `fl_ctx_mag` (≥ 0.087 px median flow
around the candidate), which covers 116 of B3's 345 false-positive candidates per repetition.
* Flow removes 15 of them (13%).
* The flow arm keeps 123 high-motion false positives of its own, against B3's 116.
* So flow's improvement is not concentrated on camera motion, which is the mechanism the hypothesis named. The
  benefit is diffuse.

### 4.4 Direction 2: gradual transitions

**Candidate coverage before verification** (all candidates kept, official matching):

| Candidate set | Candidates | Recall | Hard | Gradual | Precision if all kept |
|---|---|---|---|---|---|
| B3 (AutoShot runs + rescue peaks) | 2,979 | 0.914 | 0.937 | 0.811 | 0.684 |
| B3 ∪ PERSIST runs (X2b) | 3,088 | 0.909 | 0.926 | 0.830 | 0.656 |
| PERSIST runs + rescue (X2c) | 2,991 | 0.909 | 0.923 | 0.845 | 0.677 |
| B3 ∪ gradual peaks (X5b) | 3,999 | **0.926** | 0.939 | **0.867** | 0.516 |

Long-window gradual candidates raise the gradual ceiling from 0.811 to 0.867 without costing hard cuts. They do so
at the price of 1,020 extra candidates, most of them false.

**X5, gradual features in the verifier:**

| Arm | F1 | ΔF1 vs B3 | p (Holm) | Reps > 0 | Gradual recall | Δ gradual recall | FP rejection |
|---|---|---|---|---|---|---|---|
| X5a B3 + 13 gradual features (P4, P5) | 0.8517 | +0.0046 [+0.0002, +0.0094] | 0.046 (0.23) | 9/10 | 0.665 | +0.016 [−0.003, +0.038], p 0.12 (Holm 0.41) | 5.4% |
| X5b B3 ∪ gradual peaks + features | 0.8485 | +0.0015 [−0.0033, +0.0064] | 0.55 | 7/10 | 0.638 | −0.010 [−0.033, +0.014] | 12.3% |

* **X5a is the strongest pre-registered single change.**
  * Its scene-level interval excludes zero (unadjusted), 9 of 10 repetitions are positive, and the group-level
    Wilcoxon p is 0.044.
  * At the candidate level: log-loss Δ −0.0130 [−0.0219, −0.0045] and AUC Δ +0.0068 [+0.0023, +0.0117].
  * It fails the pre-registered rule (Holm-adjusted p 0.23), so it is reported as **no demonstrated improvement**.
* **The fade and dissolve features carry information B3 does not have.** Their out-of-fold R² from B3's features is
  about zero: `g_dip` 0.01, `g_peak` 0.16, `g_mono_pre` and `g_mono_post` below 0, `g_dis_res` below 0. The
  long-window histogram distances are largely redundant (0.68–0.90).
* **X5b:** the verifier keeps fewer of the extra gradual candidates than it should. Recall falls while precision
  rises, so the higher candidate ceiling does not turn into recall.

## 5. Gradual-transition-specific and segment-level metrics

### 5.1 Label agreement: the two annotations of the same videos disagree substantially

TransVLM's expert re-annotation of the same 200 videos was scored as if it were a detector against SHOT's labels.

| | P | R | F1 | Hard R | Gradual R | TransVLM scorer, mean over tolerances: segment F1 / time F1 / mABE |
|---|---|---|---|---|---|---|
| all 200 videos | 0.898 | 0.704 | **0.790** | 0.726 | 0.603 | 0.805 / 0.633 / 0.321 s |
| 191 cached videos | 0.900 | 0.709 | 0.793 | 0.733 | 0.600 | 0.805 / 0.648 / 0.310 s |
| 178, without the 13 frame-count mismatches | 0.899 | 0.706 | 0.791 | 0.729 | 0.596 | 0.803 / 0.645 / 0.313 s |

* SHOT has 2,516 transitions and TransVLM 2,100 segments. The point scorer sees 1,973 of TransVLM's: 94 segments run
  past the first or last frame (92 of them at the end), and 33 merge with a neighbour once rounded to frames.
* About 30% of SHOT's transitions (744) have no counterpart in TransVLM's labels, and 10% of TransVLM's (201) have
  none in SHOT's.
* For gradual transitions that both mark, the two intervals overlap with a mean IoU of only 0.45.
* This disagreement is between two human label sets. It is more than ten times larger than the verifier differences
  in this report (0.004–0.012 F1).

**Do the method differences hold under the second label set?** The same out-of-fold decisions were rescored
against TransVLM's labels:

| Comparison | ΔF1, SHOT labels | ΔF1, TransVLM labels |
|---|---|---|
| B3 vs AutoShot Raw | +0.0117 [+0.0011, +0.0222] | **−0.0083 [−0.0196, +0.0018]** (0/10 reps > 0) |
| OmniShotCut vs B3 | −0.0116 [−0.0219, −0.0010] | +0.0034 [−0.0083, +0.0146] |
| X3c flow vs B3 | +0.0040 [−0.0003, +0.0091] | +0.0008 [−0.0036, +0.0048] |
| X5a gradual vs B3 | +0.0046 [+0.0002, +0.0094] | +0.0002 [−0.0058, +0.0056] |
| E1 B3-all vs B3 (exploratory) | +0.0066 [+0.0000, +0.0143] | +0.0044 [−0.0024, +0.0105] (10/10 reps > 0) |
| X6 learned spans vs native spans | +0.0030 [+0.0011, +0.0056] | **+0.0018 [+0.0002, +0.0044]** (10/10) |

* Against TransVLM's labels every method except PERSIST has precision near 0.69 and recall near 0.87. The
  re-annotation marks fewer transitions.
* B3's round-1 advantage over raw AutoShot comes with lower precision on the second label set (0.687 vs 0.699). The
  extra transitions B3 recovers are partly ones that only SHOT's annotators marked.
* Method rankings agree only weakly between the two label sets: Kendall τ = 0.29 over 12 methods, p = 0.19.

**Consequence.** On SHOT200, an F1 difference of 0.005–0.01 between verifiers mostly measures agreement with SHOT's
labelling conventions. Only effects that hold under both label sets, like X6, should be treated as robust.

### 5.2 Gradual transitions under the point scorer, and their localisation

The table covers matched gradual SHOT events, scored against SHOT labels with counts pooled over repetitions.

| Method | Gradual recall | Short (1–4 frames) / long (≥ 5) recall | Mean IoU | IoU ≥ 0.5 | Median start / end error (frames) | Predicted as a point |
|---|---|---|---|---|---|---|
| AutoShot Raw | 0.619 | 0.613 / 0.630 | 0.112 | 0.114 | 1 / 2 | 75% |
| B3 (= X6 native spans) | 0.649 | 0.656 / 0.633 | 0.115 | 0.118 | 1 / 2 | 74% |
| OmniShotCut + verifier | 0.664 | 0.653 / 0.687 | 0.158 | 0.143 | 1 / 2 | 54% |
| PERSIST X1a (paper protocol) | 0.507 | 0.485 / 0.551 | 0.274 | 0.249 | 2 / 2 | 20% |
| X5a B3 + gradual features | 0.665 | 0.668 / 0.658 | 0.117 | 0.118 | 1 / 2 | 74% |
| E1 B3-all (exploratory) | 0.661 | 0.658 / 0.666 | 0.119 | 0.122 | 1 / 2 | 74% |
| **X6(iii) B3 decisions, learned spans** | 0.665 | 0.675 / 0.643 | **0.297** | **0.321** | **1 / 1** | 33% |
| X6(i) B3 decisions, point spans | 0.646 | 0.653 / 0.633 | 0 | 0 | 1 / 2 | 100% |
| TransVLM labels (second annotation) | 0.600 | | 0.452 | 0.478 | 1 / 2 | 0% |

Short/long is a descriptive split added after the plan.

**X6, start and end instead of points.** The point detectors report three-quarters of the gradual transitions they
find as a single cut. Learning the start and end offsets out-of-fold, with B3's decisions held fixed, changes this:

| Measure | Learned spans | Native spans | Difference [95% CI] |
|---|---|---|---|
| Mean IoU | 0.297 | 0.115 | **+0.182 [+0.146, +0.218]** |
| Share with IoU ≥ 0.5 | 0.321 | 0.118 | **+0.203 [+0.156, +0.254]** |
| Mean boundary error (frames) | 1.96 | 2.15 | −0.18 [−0.29, −0.07] |

The CIs come from a paired source-group bootstrap. The learned spans also raise point-scorer F1 slightly, by
+0.0030 [+0.0011, +0.0056] on SHOT labels (p = 0.001) and +0.0018 [+0.0002, +0.0044] on TransVLM labels. Both
are 10 of 10 repetitions. X6 is a secondary, pre-registered comparison, not in the primary family. It is the only
change in this study whose benefit holds under both label sets.

### 5.3 TransVLM's segment metrics (mean over the 0–0.5 s tolerance sweep, SHOT labels)

| Method | Segment F1 | Time F1 | mABE (s) |
|---|---|---|---|
| AutoShot Raw | 0.862 | 0.804 | 0.050 |
| B3 | 0.869 | 0.809 | 0.052 |
| X5a | 0.874 | 0.814 | 0.050 |
| E1 | 0.877 | 0.815 | 0.049 |
| X6(iii) learned spans | 0.871 | 0.812 | 0.052 |
| OmniShotCut + verifier | 0.861 | 0.727 | 0.157 |
| PERSIST X1a | 0.765 | 0.619 | 0.159 |

Hard cuts dominate these metrics: 82% of events. On TransVLM's own labels, the learned spans give the highest
time-level F1 of every method compared: 0.6175, against 0.6126 for AutoShot Raw and 0.6088 for B3.

## 6. The primary family and the decision rule

| Id | Arm | Metric | Estimate [95% CI] | p | Holm p | Reps > 0 | Verdict |
|---|---|---|---|---|---|---|---|
| P1 | X2a B3 + PERSIST features | F1 | +0.0001 [−0.0040, +0.0041] | 0.960 | 0.960 | 6/10 | no demonstrated improvement |
| P2 | X2b B3 ∪ PERSIST runs | F1 | −0.0047 [−0.0114, +0.0018] | 0.170 | 0.412 | 0/10 | no demonstrated improvement |
| P3 | X3c B3 + flow | F1 | +0.0040 [−0.0003, +0.0091] | 0.103 | 0.412 | 9/10 | no demonstrated improvement |
| P4 | X5a B3 + gradual features | F1 | +0.0046 [+0.0002, +0.0094] | 0.046 | 0.230 | 9/10 | no demonstrated improvement |
| P5 | X5a B3 + gradual features | gradual recall | +0.016 [−0.003, +0.038] | 0.119 | 0.412 | 7/10 | no demonstrated improvement |

None of the five pre-registered primary hypotheses meets the decision rule (Holm p < 0.05, interval above zero, at
least 8 of 10 repetitions positive).

**Per-video view** (pooled over repetitions, 187 videos with at least one transition):

| Comparison | Wins | Ties | Losses | Group Wilcoxon p |
|---|---|---|---|---|
| X2a vs B3 | 77 | 47 | 63 | 0.095 |
| X2b vs B3 | 77 | 29 | 81 | 0.57 |
| X3c vs B3 | 69 | 39 | 79 | 0.53 |
| X5a vs B3 | 77 | 41 | 69 | 0.044 |
| E1 vs B3 | 87 | 30 | 70 | 0.20 |
| OmniShotCut vs B3 | 65 | 21 | 101 | 0.009 |

The median per-video difference is 0 for every Round 2 arm, and −0.005 for OmniShotCut. Improvements of this size
come from a minority of videos.

**Exploratory and post hoc** (never used for claims):
* E1 "B3-all" (B3 + PERSIST + flow + gradual): F1 0.8536, +0.0066 [+0.0000, +0.0143], p = 0.065, 10/10
  repetitions positive, 12.7% of false positives rejected. Against TransVLM's labels: +0.0044 [−0.0024, +0.0105],
  10/10.
* PH2 (flow + gradual, without PERSIST): the same, F1 0.8536, +0.0065 [−0.0001, +0.0143].
* PH1, PERSIST proposals without chaining: no change.

## 7. Runtime and memory

Each component was measured alone on this machine, in its own process, on a fixed subset of SHOT200 videos:
* every 16th video (12 videos, 10,232 frames);
* every 48th video (4 videos, 3,032 frames) for the slow single-thread and ensemble PERSIST runs.

The machine is a 4-core Intel Xeon at 2.30 GHz, with Python 3.13 and PyTorch 2.16 on CPU.

| Component | Threads | ms per 1,000 frames | Frames per second | Extra peak memory (MB) |
|---|---|---|---|---|
| PERSIST v1.2.0 seed 11, crop input | 4 | 14,962 | 66.8 | +364 |
| PERSIST v1.2.0 seed 11, crop input | 1 | 46,029 | 21.7 | +348 |
| PERSIST three-seed ensemble (39.6M parameters) | 4 | 44,901 | 22.3 | +441 |
| Optical-flow signals (Farnebäck, 48x27) | 1 | 304 | 3,285 | +30 |
| Flow features (10 per candidate) | 1 | 16 (848 per 1,000 candidates) |  |  |
| Gradual signals (histograms, luminance) | 1 | 15 | 67,983 | +108 |
| Gradual candidate search (D8 peaks) | 1 | 25 |  |  |
| Gradual features (13 per candidate) | 1 | 19 (1,014 per 1,000 candidates) |  |  |
| B3: frame-difference rescue signals | 1 | 21 |  | +72 |
| B3: SBDV2 C++ local features | 1 | 4 (214 per 1,000 candidates) |  |  |
| Verifier prediction, B3 (46) / B3-all (79 features) | 4 | 2.4 / 2.6 per 1,000 candidates |  |  |

Extra peak memory is measured above each worker process's baseline after imports, which is about 650 MB including
PyTorch. Weight files: PERSIST seed 11 is 52.8 MB; the frozen B3 verifier is 0.2 MB.

* **B3's own work** after AutoShot costs about 25 ms per 1,000 frames: rescue signals, SBDV2 features and
  prediction, with about 18 candidates per 1,000 frames.
* **Optical flow** adds about 320 ms per 1,000 frames, about 13 times B3's own work but still about 125 times
  faster than real time for 25 fps video.
* **Gradual features** add about 60 ms per 1,000 frames. They also need the flow signals.
* **PERSIST** adds about 15,000 ms per 1,000 frames on 4 threads (67 fps), which is about 600 times B3's own
  work and 2.7 times faster than real time for 25 fps video. It needs about 360 MB more memory. The three-seed
  ensemble triples the time.
* In the B3 + PERSIST arms, almost all of the added inference cost is PERSIST, and it bought no accuracy.
* AutoShot and OmniShotCut were not run in this round. Their outputs are inputs to the study, and both need a GPU or
  the Windows application.
* Candidate tables for all arms took about one minute to build for 191 videos on one core. That covers flow and gradual
  signals, SBDV2 features for four candidate sets and the feature tables.
* Fitting one arm for 10 repetitions of nested 5-fold CV took 29–43 s for B3-style arms and 74–75 s for
  OmniShotCut arms, on one core.

## 8. Limitations

1. **One development set, reused.** Everything here is out-of-fold, but on the same 191 SHOT200 videos that round 1
   used to design B3. The pre-registration limits analytic flexibility. It does not remove the fact that B3 itself was
   chosen on these videos, so the B3 reference may be slightly optimistic. None of the new arms is a confirmed
   improvement, and all need the held-out test.
2. **Labels are the binding constraint.** Two expert annotations of the same videos agree at F1 0.79. Most method
   differences shrink or change sign under the second label set (section 5.1). This study cannot say which
   annotation is right for the disputed events; that needs adjudication by people looking at the frames.
3. **PERSIST was run on 48x27 caches, not decoded video.** The crop emulation gives the network about 24x24 cache
   pixels per frame instead of 112x112 decoded pixels. Two observations suggest it keeps most of PERSIST's ability to
   rank frames:
   * the in-sample optimum (0.799) is close to the published 0.7953;
   * the out-of-fold threshold reaches 0.790.

   The full-frame variant leads to the same conclusions: F1 0.750 at the published threshold, and features that
   change nothing (S2a).

   But calibration is clearly shifted, and features computed from miscalibrated probabilities may be weaker than they
   would be on full-resolution input. The three-seed ensemble was not run over all videos: it is about three times the
   cost and was optional in the plan. PERSIST's raw latent trajectory was not used directly; its persistence evidence
   enters only through the four gates, which are functions of that trajectory.
4. **9 of the 200 videos are missing,** because their frame caches exceed the Drive connector's limit. 286
   ground-truth events cannot be analysed.
5. **Flow is computed on 48x27 frames.** Farnebäck at this resolution cannot see small motions, and a full-resolution
   or learned flow (as in TransVLM's NeuFlow v2) might carry more information. Flow here is a cheap proxy by design.
6. **Gradual events are few.** There are 412 gradual events, about 80 per outer fold. The gradual-recall comparisons
   (P5) have intervals about 0.04 wide, and 0.06–0.13 wide for the PERSIST-proposal arms.
7. **Statistical scope.** Bootstrap and sign-flip resampling are over 175 source groups. They treat the 10 repetitions
   as one pooled estimate, not 10 independent replications, and the per-repetition counts are reported only as a
   stability check. The decision rule is deliberately strict. X5a would pass an unadjusted single test, and it is
   reported as not demonstrated because it was one of five primary tests.
8. **Post hoc analyses** (PH1, PH2, the X2b chaining diagnosis, the short/long gradual split) were written after
   seeing the pre-registered results. They explain those results and are not evidence of improvement.

## 9. Recommendation: the strongest next research contribution

**Resolve the label disagreement before chasing smaller F1 gains, then build on span prediction.**

1. **A label-noise audit of SHOT200 using TransVLM's re-annotation.** This is the highest-value next step.
   * About 750 SHOT transitions have no TransVLM counterpart, and about 200 TransVLM segments are not in SHOT.
   * Adjudicate a stratified sample of these disputed events, or all of them: hard and gradual, with and without
     detector support.
   * The result is a consensus label set plus an "ambiguous" ignore list. Round 1's scorer already supports ignore
     spans (`count_with_ignore`).
   * Why it matters: every SHOT200 verifier comparison is limited by an annotation disagreement more than ten
     times larger than the effects being measured, and B3's own round-1 advantage disappears under the second
     annotation.
     Without consensus labels, no verifier improvement of the size seen in this study (0.004–0.012 F1) can be called
     a real improvement rather than a better fit to one annotator's conventions.
   * It also answers a question the held-out test will face, so its protocol should include a second annotator (as
     the held-out plan already proposes) and the same ignore-span rule.
2. **Segment output for gradual transitions** (X6 plus Direction 2). This is the most promising method direction.
   * Learned start/end offsets more than double gradual-transition overlap: mean IoU 0.12 → 0.30, IoU ≥ 0.5 from 12%
     to 32%. They change no decision. At inference they need the gradual features and the flow signals those use, about
     0.35 s per 1,000 frames.
   * It is the only change that also helps under the second label set.
   * Next step: freeze span prediction as a separate post-processor of B3. This needs no retraining of the frozen B3
     artifact; the offsets model is new and separate. Pre-register segment-level metrics for the held-out test.
   * The long-window fade and dissolve features (X5a) are the natural inputs. They carry information B3 lacks and
     improve candidate-level fit, and their F1 gain (+0.005) should be re-tested only on adjudicated labels or
     held-out data.
3. **Do not integrate PERSIST in this form.** On this input it is a weaker detector than AutoShot. Its features are
   largely redundant with B3's, and its proposals do not add recall that verification can keep. It costs about
   15 s per 1,000 frames on four CPU threads, about 600 times B3's own per-frame work.
   * Its one useful property is gradual-transition proposals. Revisit it only with full-resolution decoding and
     recalibrated thresholds, or as an AutoShot-free CPU detector (X2c reaches AutoShot Raw's F1 without AutoShot).
4. **Keep optical flow as a cheap feature family, not a headline.** Flow adds information at the candidate level
   for about 0.3 s per 1,000 frames. The scene-level gain is not demonstrated and does not come from camera-motion
   cases.
   * Once adjudicated labels exist, flow + gradual features without PERSIST (PH2) is the candidate to pre-register
     for confirmation.
   * Exploratory evidence: E1 gives +0.0066 on SHOT labels and +0.0044 on TransVLM labels, positive in 10 of 10
     repetitions under both. PH2, the same without PERSIST, matches it on SHOT labels (+0.0065) and was not rescored
     on TransVLM's.

What should *not* change: the frozen B3 artifact, the held-out protocol and the production pipeline. Nothing in this
study justifies changing them before the held-out test.

## 10. Hashes and reproducibility

`results/MANIFEST.json` records SHA-256 hashes for:
* the SHOT200 input files, re-verified against round 1's expected hashes;
* a digest over the 191 frame caches;
* the PERSIST v1.2.0 weights:
  * seed 11 `model.safetensors`: `cf4eb5c9…f170`;
  * config `09c01cc2…ff41`;
  * seeds 1 and 21;
* TransVLM's `autoshot_test` label files;
* the locally built SBDV2 library: `badf33e2…e9a721`;
* the shipped SBDV2 model;
* every round-1 frozen artifact. The frozen B3 verifier `d347333f…a9a3` is unchanged, checked before and after
  every script;
* digests of the PERSIST output sets;
* the cached Round 2 tables;
* every Round 2 code file and result file;
* software versions.

Per-video tables and model outputs were written outside the repository.
