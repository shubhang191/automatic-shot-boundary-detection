# Research results

This page separates what was measured fairly from what was only a replay on training data. All numbers are pooled micro F1 under the official two-frame-tolerance interval protocol: precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN).

| Configuration (F1) | SHOT200, out of fold (191 videos) | RAI, zero-shot (10 videos) | BBC, zero-shot (11 episodes) |
|---|---:|---:|---:|
| AutoShot Raw | 0.835 | 0.917 | 0.954 |
| AutoShot + C++ | 0.840 | 0.904 | 0.939 |
| AutoShot + Python | 0.840 | 0.893 | 0.950 |
| AutoShot + B3 (research) | 0.849 | 0.896 | 0.953 |
| Omni v1.5 Raw | 0.766 | 0.852 | 0.970 |
| Omni v1.5 + C++ | 0.796 | 0.872 | 0.956 |
| Omni v1.5 + Python | 0.838 | 0.877 | 0.965 |
| Clean TinyCut S Raw | 0.830 | 0.860 | 0.955 |
| Clean TinyCut S + C++ | 0.840 | 0.867 | 0.943 |

SHOT200 values are the mean over 10 fold seeds of duplicate-aware grouped cross-validation (B3 is 0.847 with the stricter source grouping of Round 2). SHOT200 is the development set, so these are not held-out results. RAI and BBC use every weight and threshold frozen from SHOT200. No configuration has been tested on a newly collected held-out set.

## 1. Out-of-fold evaluation on SHOT200

191 videos and 2,230 transitions (nine videos were not available as frame caches), grouped 5-fold cross-validation with 10 fold seeds, and thresholds chosen on training videos only. Full method and intervals: [audit report](../research/sbd_improvement/REPORT.md) and [Round 2 report](../research/sbd_round2/REPORT.md). Every number in this section is exploratory, because SHOT200 shaped the design of the methods.

| System | Raw F1 | In-sample replay F1 | Out-of-fold F1, mean [min–max] | In-sample gain | Out-of-fold gain (seeds with 95% CI above 0) |
|---|---:|---:|---|---:|---|
| AutoShot + Python | 0.8354 | 0.8843 | 0.8395 [0.8360–0.8423] | +0.049 | +0.004 (0/10) |
| AutoShot + C++ | 0.8354 | 0.8629 | 0.8399 [0.8382–0.8419] | +0.028 | +0.005 (4/10) |
| Omni v1.5 + Python | 0.7657 | 0.8824 | 0.8377 [0.8326–0.8426] | +0.117 | +0.072 (10/10) |
| Omni Preview + Python | 0.7776 | 0.8750 | 0.8389 [0.8334–0.8453] | +0.097 | +0.061 (10/10) |
| Omni v1.5 + C++ | 0.7657 | 0.8215 | 0.7956 [0.7943–0.7979] | +0.056 | +0.030 (10/10) |
| Clean TinyCut S + C++ | 0.8295 | 0.8542 | 0.8402 [0.8383–0.8429] | +0.025 | +0.011 (10/10) |

Omni Preview + C++ was not audited. TinyCut's training videos are not documented, so its raw row is not a held-out result either.

**B3** (AutoShot candidates, frame-difference rescue candidates and a new verifier) is a research prototype, not part of the app.

* Duplicate-aware folds: F1 0.8490 [0.8468–0.8536], +0.014 over raw AutoShot. B3 was picked after about ten variants had been compared, so this carries selection optimism.
* Source-grouped folds (Round 2): F1 0.8470 [0.8422–0.8500], +0.012 [+0.001, +0.022] over raw AutoShot.
* **X6** keeps B3's decisions and learns where each transition starts and ends. Mean overlap (IoU) with true gradual transitions rose from 0.115 to 0.297.
* Round 2's five pre-registered improvements over B3 (PERSIST, optical flow and gradual features) were not demonstrated.

**The labels themselves disagree.** TransVLM's independent re-annotation of the same videos agrees with the SHOT200 labels at only F1 0.79. Under those labels B3's advantage over raw AutoShot disappears (−0.008 [−0.020, +0.002]). Differences of 0.005 to 0.01 on SHOT200 are within labelling convention.

## 2. Zero-shot benchmarks on RAI and BBC Planet Earth

Full tables, intervals and data checks: [cross-dataset report](../research/cross_dataset_eval/REPORT.md). Raw result files: [results](../research/cross_dataset_eval/results/).

| Dataset | Videos | Transitions (hard / gradual) |
|---|---:|---|
| RAI | 10 | 977 (723 / 254) |
| BBC Planet Earth | 11 | 4,844 (4,708 / 136) |
| BBC episodes 2, 10, 11 | 3 | 1,221 (1,152 / 69) |

| Configuration (F1) | RAI | BBC, 11 episodes | BBC, episodes 2, 10, 11 |
|---|---:|---:|---:|
| AutoShot Raw | 0.917 | 0.954 | 0.952 |
| AutoShot Hysteresis | 0.918 | 0.953 | 0.951 |
| AutoShot + C++ SBDV2 | 0.904 | 0.939 | 0.935 |
| AutoShot + Legacy Python | 0.893 | 0.950 | 0.953 |
| AutoShot + Frozen B3 | 0.896 | 0.953 | 0.945 |
| AutoShot + Frozen B3 + Frozen X6 | 0.896 | 0.953 | 0.946 |
| OmniShotCut v1.5 Raw | 0.852 | 0.970 | 0.962 |
| OmniShotCut v1.5 + C++ SBDV2 | 0.872 | 0.956 | 0.951 |
| OmniShotCut v1.5 + Legacy Python | 0.877 | 0.965 | 0.963 |
| Clean TinyCut S Raw | 0.860 | 0.955 | 0.940 |
| Clean TinyCut S (close=3 decoder) | 0.870 | 0.958 | 0.941 |
| Clean TinyCut S + C++ SBDV2 | 0.867 | 0.943 | 0.927 |

* **AutoShot against OmniShotCut v1.5 (raw, added after seeing the results).** OmniShotCut minus AutoShot is −0.065 [−0.125, −0.016] on RAI (p=0.016; better on 1 video, equal on 1, worse on 8) and +0.017 [+0.002, +0.043] on BBC (p=0.028; better on 8 episodes, worse on 3). Neither detector leads on both.
* **Verifiers do not reliably transfer.** No RAI difference survives Holm correction. On BBC every verifier lowers pooled F1, and AutoShot + C++ is worse on 11 of 11 episodes (Holm p=0.0088).
* **X6** raised mean gradual IoU over B3 from 0.013 to 0.178 on RAI and from 0.019 to 0.060 on BBC.
* **BBC episode 8 (*Ocean Deep*).** Raw AutoShot drops to 0.8006 (275 TP, 3 FP, 134 FN). B3 improves it to 0.8284 (292, 4, 117). OmniShotCut scores 0.9570 (401 of 409 found).
* **TinyCut and BBC.** The shipped TinyCut's training videos are not documented, so exposure to BBC cannot be ruled out. Episodes 2, 10 and 11 are shown separately for that reason.

## 3. Runtime and deployment summary

Verification only, in milliseconds per 1,000 frames, from the Colab benchmark runs. Decoding and detector inference are extra and much larger.

| Stage | RAI | BBC |
|---|---:|---:|
| C++ SBDV2 verifier | 1.3–1.4 | 1.0–1.3 |
| Python verifiers | 81–119 | 87–119 |
| B3 features and verification | 68 | 62 |
| X6 span step (additional) | 596 | 640 |

The native C++ verifier's command-line check used 24 MB peak memory on a 15,000-frame video and 204 MB on a 73,985-frame episode in RAM mode (60 MB and 279 MB streaming). Details: [RAI runtime](../research/cross_dataset_eval/results/rai/rai_all10_runtime.csv), [BBC runtime](../research/cross_dataset_eval/results/bbc/bbc_all11_runtime.csv) and the [Round 2 results](../research/sbd_round2/results/). The app itself has been validated only on the pinned Windows CPU setup ([validation scope](VALIDATION.md)).

## 4. Historical In-Sample Replay Archive (Superseded — Do Not Use for Generalization Claims)

> ⚠️ **Superseded.** The Python and C++ verifier rows score the shipped verifier models on the same SHOT200 videos they were fitted on. Refitting the same models out of fold (191 videos, 10 fold seeds) shows that about 91% of the AutoShot Python verifier's gain over raw AutoShot, and about 83% of the AutoShot C++ verifier's gain, came from that reuse. The often quoted F1 0.8890 (AutoShot + Python) and 0.8667 (AutoShot + C++) are therefore replay checks, not estimates of accuracy on new videos.

200 videos, 2,516 annotated transition events. Counts transcribed from the locked academic evidence ledger and final reviewed report; [CSV](historical_results.csv). The eight Raw/C++ rows retain the cached summary and the three fitted Python rows are the reported apparent evaluations. All eleven configurations are selectable in the app; that does not establish identity between historical cached predictions and current live inference.

| Configuration | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| AutoShot_CPP | 2083 | 208 | 433 | 0.9092 | 0.8279 | 0.8667 |
| TinyCut_Clean_CPP | 2078 | 252 | 438 | 0.8918 | 0.8259 | 0.8576 |
| AutoShot_Raw_CACHE | 2098 | 377 | 418 | 0.8477 | 0.8339 | 0.8407 |
| Omni_Preview_CPP | 1993 | 236 | 523 | 0.8941 | 0.7921 | 0.8400 |
| TinyCut_Clean_Raw | 2097 | 424 | 419 | 0.8318 | 0.8335 | 0.8326 |
| Omni_v15_CPP | 1939 | 221 | 577 | 0.8977 | 0.7707 | 0.8293 |
| Omni_Preview_Raw_CACHE | 2018 | 613 | 498 | 0.7670 | 0.8021 | 0.7841 |
| Omni_v15_Raw_CACHE | 1960 | 592 | 556 | 0.7680 | 0.7790 | 0.7735 |
| AutoShot_Python_apparent | 2199 | 232 | 317 | 0.9046 | 0.8740 | 0.8890 |
| Omni_Preview_archive_Python_apparent | 2167 | 256 | 349 | 0.8943 | 0.8613 | 0.8775 |
| Omni_v15_Python_apparent | 2173 | 219 | 343 | 0.9084 | 0.8637 | 0.8855 |

TinyCut here is the clean deployed single-member S model (18,433 parameters), not the older five-member ensemble. C++ median classifier-stage times in the accompanying CSV exclude decoding, model inference, UI and export; they are not end-to-end latency.

SHOT200 was reused during model selection and development. The fitted Python scores may be in-sample; source-disjoint independent evaluation was not completed. Neither apparent Python gains nor software tests establish unseen-source superiority. The current Preview weights have verified official identity, but the historical Preview prediction JSON has no creation-time checkpoint SHA: its lineage to the current Preview file remains unresolved. The archived count audit recorded 189 fully agreeing and 11 discrepant rows among 200, plus distinct terminal omissions; this repository does not repair those predictions. Duplicate content was also identified (199 unique files in 200), so no independent-sample inference is claimed. This project does not claim state-of-the-art performance. No SHOT/BBC/ad media or annotations are redistributed.
