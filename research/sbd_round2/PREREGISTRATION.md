# Round 2 study plan (written before any Round 2 result was computed)

This plan was committed before any Round 2 score, feature or metric existed. At the time of writing only these had been
run: (1) round-1 reproduction checks (28/28 round-1 tests pass with the data; the B3 recipe's out-of-fold counts for
fold seeds 1000 and 1001 reproduce exactly: 1910/370/320 and 1880/313/350 TP/FP/FN with identical thresholds),
(2) descriptive ground-truth statistics (event counts, gradual-transition lengths, frame rates), and (3) PERSIST
inference had been started; it writes model outputs only and no metric is computed from them before this plan is pushed.

Everything below (arms, feature definitions, parameters, statistics, decision rules) is fixed. Anything added later is
labelled **post hoc** in the report.

## 1. Data and protection rules

* SHOT200 development set, the 191 videos that have 48x27 frame caches: 2,230 ground-truth transitions (1,818 hard
  cuts, 412 gradual). Gradual lengths (frames strictly between the two shots): median 3, 75th percentile 5, 90th 10,
  95th 13, 99th 20. Frame rates: 139 videos at 25 fps, 52 at 23.98 to 60 fps.
* The 100-video held-out collection is not used, referenced or opened. No detector is run on it.
* The frozen B3 artifact (`research/sbd_improvement/frozen_candidates/b3_rescue_verifier.joblib`, SHA-256
  `d347333f…a9a3`) is never retrained, modified or re-saved. Its hash is checked before and after every experiment.
  On SHOT200 it is in-sample (it was fitted on these videos), so it is never reported as an out-of-fold result.
  "B3" in every table means the B3 **recipe** refitted out-of-fold, exactly as in round 1 (E04b).
* No production file, model, checksum, test or dependency pin is changed. All Round 2 code and results live in
  `research/sbd_round2/`; round-1 code is imported read-only. Data, frames, labels and per-video tables with
  ground-truth-derived counts stay outside the repository.
* TransVLM's independent re-annotation of the same 200 SHOT test videos (`benchmark/labels/autoshot_test`, CC BY 4.0) is
  used only as a second label set for segment-level agreement and robustness checks, never for training or tuning.

## 2. Common protocol (identical for every learned arm)

* Learner: a clone of the shipped AutoShot Python verifier's HistGradientBoostingClassifier (the round-1 B3 learner),
  unchanged hyperparameters. OmniShotCut arms use a clone of the shipped OmniShotCut verifier model (round-1 E02).
* Outer CV: grouped 5-fold, **source groups** (the exact duplicate pair plus the 13 footage-sharing groups of round-1
  E07), 10 repetitions with fold seeds 1000-1009.
* Threshold: chosen by an inner grouped 3-fold CV on the training videos only (seed 7000 + 10 x repetition), grid
  0.20-0.80 step 0.05, maximising micro F1 of the built scenes (round-1 `sbdlab.cv.oof`, unchanged).
* Labels: event-aware labels (one positive candidate per real transition), as B3.
* Scoring: the official AutoShot scorer (tolerance 2, ordered one-to-one matching), unchanged, is the primary metric.

## 3. Reference methods (same 191 videos, same folds)

| Id | Method |
|---|---|
| R0a | AutoShot Raw (official decoder, p > 0.296), no fitting |
| R0b | B3 recipe out-of-fold (AutoShot runs p > 0.10 + frame-difference rescue peaks; C++ SBDV2 30 local + 6 AutoShot score features + 10 flags) |
| R0c | OmniShotCut v1.5 + Python verifier out-of-fold (round-1 E02/E08 protocol) |

## 4. Direction 1: PERSIST (Lin et al., BMVC 2026; v1.2.0 weights, seed 11 unless stated)

PERSIST is run once per input variant over all frames (`edges="full"`; the paper's `edges="paper"` coverage is
reproduced by masking, see `r2lab/persist_scores.py`). Only 48x27 full-frame caches exist, so two input variants are
fixed in advance: **crop** (primary: the cache frame passes through PERSIST's own preprocess, short side 128 and centre
crop 112, so the network sees its training geometry at lower effective resolution) and **full** (sensitivity: the
27x48 cache frame is given to the network directly). The three-seed ensemble is optional (compute permitting) and
exploratory.

* **X1 PERSIST as an independent detector.** X1a paper protocol (p >= 0.5 on paper coverage, scenes by the
  TransNetV2/AutoShot rule) = primary, compared with PERSIST's published 0.7953 on the AutoShot test set as a fidelity
  check of the cache emulation; X1b the `persist_sbd` package decoder at 0.5; X1c threshold chosen out-of-fold by the
  inner rule (grid 0.05-0.95 step 0.05) with the paper decoder; X1d = X1a on the full variant.
  Expectation: below AutoShot Raw (AutoShot was trained on SHOT's training split, PERSIST only on ClipShots).
* **PERSIST features** (10 per candidate (a, b)): the six B3 score features computed with the same `p_feats` function
  on PERSIST probabilities (`ps_at, ps_max_near, ps_run_mean, ps_ctx, ps_contrast, ps_density`) and the four TRCS gates
  (`ps_g_change, ps_g_transient, ps_g_return, ps_g_joint`) at the frame of the highest PERSIST probability in
  [a-2, b+2].
* **X2a B3+P** (primary P1): B3 candidates; B3 features + 10 PERSIST features.
* **X2b B3 union P** (primary P2): candidates = B3 candidates plus PERSIST runs (the B3 candidate rule applied to PERSIST
  probabilities: base threshold 0.5, low threshold 0.10), merged with B3's merge rule (PERSIST ranked after AutoShot
  and before rescue peaks); features = X2a + flags `in_ps_base, in_ps_low`.
* **X2c P-B3** (secondary): PERSIST replaces AutoShot. Candidates = PERSIST runs plus rescue peaks; features = C++ 30 +
  10 PERSIST features + flags. Tests PERSIST as the proposal generator for B3-style verification.
* **X2d Omni+P** (secondary): OmniShotCut v1.5 Python verifier features + 10 PERSIST features, against R0c.
* Reported for every arm: P, R, F1, false-positive rejection relative to B3 ((FP_B3 - FP)/FP_B3), recall change,
  CPU cost per 1,000 frames.
* Hypothesis H1 (P1): PERSIST's persistence evidence lets the verifier reject transient false positives (flashes,
  motion) that B3 keeps, lowering FP at equal recall.

## 5. Direction 3: optical flow (X3)

OpenCV Farnebäck dense flow on the 48x27 grey frames (`cv2.COLOR_RGB2GRAY`), parameters fixed: pyr_scale 0.5,
levels 2, winsize 7, iterations 3, poly_n 5, poly_sigma 1.1, flags 0. A 2-pixel border is excluded from all statistics.
For a pair (i, j): r(i, j) = mean |grey_i - grey_j warped onto i by the flow|, d(i, j) = mean |grey_i - grey_j|.
Ten features for candidate (a, b):

| Feature | Definition |
|---|---|
| `fl_res` | r(a, b) / (d(a, b) + 1): share of the change that motion cannot explain |
| `fl_res_abs` | r(a, b) / 255 |
| `fl_fb` | mean forward-backward error, pixels: abs(F_ab(x) + F_ba(x + F_ab(x))) |
| `fl_aff_r2` | R^2 of a least-squares affine (6-parameter) model of F_ab |
| `fl_mag` | median flow magnitude of F_ab, pixels |
| `fl_ctx_mag` | median of the per-pair median magnitudes over consecutive pairs in [a-8, a) and [b, b+8) |
| `fl_ctx_res` | median of r/(d+1) over the same context pairs |
| `fl_res_contrast` | `fl_res - fl_ctx_res` |
| `fl_skip` | r(a-1, b+1) / (r(a, b) + 1): small when the change does not persist (transient) |
| `fl_cont` | cosine between the mean flow vectors of the 3 pairs before a and the 3 pairs after b (+0.01 in the norm product) |

* X3a redundancy: out-of-fold R^2 (grouped 5-fold, default HistGradientBoostingRegressor) of each flow feature predicted
  from the 46 B3 features.
* X3b candidate level: out-of-fold log-loss and ROC AUC of B3+flow vs B3 on identical candidates, group bootstrap CI.
* **X3c B3+flow vs B3 F1** (primary P3).
* X3d false positives in high-motion context (top tercile of `fl_ctx_mag` among B3's out-of-fold false positives):
  how many each arm removes.
* Hypothesis H3: flow carries information beyond the existing alignment and difference features (mc_d, mc_ratio,
  persist, d_wide, wide_ratio, pre/post_stab, loc_motion, d_adj_loc), visible first as lower candidate log-loss.

## 6. Direction 2: gradual transitions

### X4 segment-level evaluation (separate module, `r2lab/segments.py`; the point scorer is unchanged and stays primary)

* A transition (a, b) occupies the frame interval [a+1, b] (zero length for a hard cut) and the time interval
  [(a+1)/fps, b/fps] (fps from TransVLM's `videos.json`).
* Metrics: (1) TransVLM's own scorer (vendored `transvlm_eval`, unchanged) at its 11 tolerances (0-0.5 s) and `ttmean`:
  case-level F1, time-level F1, mean absolute boundary error; (2) for gradual ground-truth events matched by the
  official scorer: temporal IoU of the frame intervals, start and end errors in frames, share with IoU >= 0.5;
  (3) recall by kind (hard, gradual) with the official matching.
* Label agreement: TransVLM's labels scored against SHOT's (both scorers), giving an annotation-noise reference; every
  method is also scored against TransVLM's labels to check whether rankings hold under a second annotation. The 13 videos
  whose frame counts differ between sources are reported as a sensitivity subset.

### X5 gradual-transition evidence

Per-frame signals on the 48x27 frames: grey mean Y(t) and standard deviation S(t), a 64-bin joint RGB histogram
(4x4x4) H(t), adjacent histogram distance h(t) = 0.5 * L1(H(t), H(t+1)), and the flow residual ratio of pair (t, t+1).
Thirteen features for candidate (a, b), with Hbar(u..v) the mean histogram over frames u..v:

| Feature | Definition |
|---|---|
| `g_hist_4/8/16` | 0.5 * L1(Hbar(a-W-1..a-W+1), Hbar(b+W-1..b+W+1)) for W = 4, 8, 16 |
| `g_spread_8` | `g_hist_8` / (max h(t) over t in [a-8, b+7] + 0.01): change spread over many frames |
| `g_dip` | (min(Y(a-8), Y(b+8)) - min Y over [a-2, b+2]) / (max(Y(a-8), Y(b+8)) + 1): fade through dark |
| `g_peak` | (max Y over [a-2, b+2] - max(Y(a-8), Y(b+8))) / (max(Y(a-8), Y(b+8)) + 1): fade through bright |
| `g_mono_pre`, `g_mono_post` | Spearman correlation of Y with time over [a-8, a] and [b, b+8] |
| `g_var_dip` | max over t in [a-4, b+4] of (linear interpolation of S between a-4 and b+4 minus S(t)), / (max(S(a-4), S(b+4)) + 1): dissolve contrast dip |
| `g_dis_res` | median over t in [a-1, b+1] of the relative residual of grey_t fitted as alpha*E0 + beta*E1 + gamma (E0 = mean grey of a-5..a-3, E1 = mean of b+3..b+5) |
| `g_dis_mix` | max over the same t of min(abs(alpha), abs(beta)) / (abs(alpha) + abs(beta) + 1e-6): how much a frame is a mix of both shots |
| `g_flow_res_span` | median flow residual ratio of the pairs (t, t+1), t in [a-1, b] |
| `g_len` | b - a |

* Gradual candidates: D8(t) = 0.5 * L1(Hbar(t-8..t-6), Hbar(t+7..t+9)) for the boundary between t and t+1; local maxima
  within +-8 frames with D8 >= median(D8) + 3 * MAD(D8) (per video) and D8 >= 0.15 become candidates (t-1, t+2),
  merged into B3's candidates with lowest priority and flag `in_grad`.
* Coverage: candidate recall of hard and gradual events before verification, B3 candidates vs B3 + gradual candidates.
* **X5a B3 + 13 gradual features** (primary P4: overall F1 and, as co-primary P5, gradual recall).
* X5b B3 union gradual candidates + gradual features + `in_grad` (secondary).

### X6 start/end interval prediction

Keep decisions fixed (B3's out-of-fold decisions) and change only the spans of the kept transitions:
(i) point: (a, b) -> (m, m+1), m = floor((a+b)/2); (ii) native candidate spans; (iii) learned spans: out-of-fold
HistGradientBoostingRegressor (absolute-error loss, defaults otherwise) predicting the offsets of the matched ground
truth start and end from B3 + gradual features, trained on the positive candidates of the training folds, rounded,
b >= a+1 enforced. Evaluated with the segment metrics (X4) and the point scorer.

## 7. Exploratory (never used for claims)

"B3-all" (B3 + PERSIST + flow + gradual features), the PERSIST ensemble, and anything labelled post hoc.

## 8. Runtime and memory (X7)

CPU time per 1,000 frames (4 threads, this machine) for PERSIST, flow signals, gradual signals, SBDV2 features and
verifier prediction; peak resident memory of PERSIST inference; parameter counts and weight sizes.

## 9. Statistics and decision rules

* Primary statistic: micro-F1 difference against B3, pooled over the 10 repetitions (per-video counts summed over
  repetitions). 95% CI: paired bootstrap over source groups (5,000 resamples, seed 20261221). p-value: paired
  sign-flip randomisation over source groups (10,000 permutations, seed 20261222), two-sided.
* Primary family (Holm, alpha 0.05): P1 X2a, P2 X2b, P3 X3c, P4 X5a (F1), P5 X5a (gradual recall). Everything else is
  secondary and reported with unadjusted intervals.
* A component is called an improvement only if its Holm-adjusted p < 0.05, the pooled CI lies above 0, and at least
  8 of 10 repetitions show a positive difference. Otherwise the result is reported as "no demonstrated improvement".
  A difference that fails these rules is not rescued by subgroup analysis.
* Per-video: per-video F1 differences (videos with at least one transition), wins/ties/losses, and a Wilcoxon
  signed-rank test on source-group-level F1 differences. Per repetition: the round-1 per-seed bootstrap CI and the
  number of repetitions with CI above 0.
* No hyperparameter search: every feature parameter above is fixed; the only tuned quantity is the decision threshold,
  inside the inner CV.

## 10. Clarifications made before any result (each dated; none was prompted by a result)

* 2026-12-21, before any feature was computed on real candidates: `fl_aff_r2` is the **uncentred** R^2 (share of the
  flow field's energy explained by the affine model, relative to zero motion). The centred R^2 named in section 5 is
  about 0 for a pure camera pan (a constant field has no spatial variation to explain), which a synthetic 2-pixel pan
  showed (centred 0.07); the feature is meant to measure global-motion coherence.
