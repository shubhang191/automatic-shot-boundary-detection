# Zero-shot cross-dataset benchmarks: RAI and BBC Planet Earth

Every detector and verifier version of this project, run on two public benchmarks with all weights, thresholds, decoders and the span model frozen from SHOT200. Nothing was trained, tuned or chosen on RAI or BBC.

All numbers below come from the files in [`results/`](results/). The point scorer is the SHOT200 one (two-frame tolerance, one-to-one matching), and counts are pooled over videos.

## 1. Summary

* **No single base detector leads on both datasets.** AutoShot Raw has the higher F1 on RAI (0.917 against 0.852). OmniShotCut v1.5 Raw has the higher F1 on BBC (0.970 against 0.954).
* **Verifiers fitted on SHOT200 do not reliably transfer.** On RAI no verifier difference survives Holm correction. On BBC every verifier lowers pooled F1.
* **Frozen B3 gives no gain over AutoShot Raw** on either dataset (RAI −0.021, BBC −0.0005, both intervals include zero).
* **Frozen X6 improves gradual-transition boundaries** over B3 on both datasets, but the overlap stays low.

## 2. Data and integrity checks

| Dataset | Videos | Transitions | Hard | Gradual | Frames | Median frames between shots, gradual |
|---|---:|---:|---:|---:|---:|---:|
| SHOT200 (development, for reference) | 200 | 2,516 | 2,078 | 438 | about 1,000 per video | 3 |
| RAI | 10 | 977 | 723 | 254 | 147,625 | 19 |
| BBC Planet Earth | 11 | 4,844 | 4,708 | 136 | 809,827 | 40 |
| BBC episodes 2, 10, 11 | 3 | 1,221 | 1,152 | 69 | subset of BBC | |

**RAI labels** come from the Imagelab Shot Detector package, not from the scene annotations in the "RAI dataset" archive.

* Three rows with typing errors were corrected, in videos 4 (one row) and 8 (two rows).
* Eight empty "shots" in video 1, inside one long wipe, were removed.
* The largest picture change falls exactly on the labelled frame for 720 of 723 hard cuts (modal offset 0, 99.6%).
* Official labels against TransVLM's re-annotation: F1 0.9255 (TP 926, FP 98, FN 51). Twelve TransVLM segments could not be used as transitions.

**BBC labels** are downloaded from Zenodo record 14865504 and checked by MD5. Three pairs of shots share one frame and are read as hard cuts.

* Modal offset 0 for 4,652 of 4,708 hard cuts (98.8%).
* Official labels against TransVLM's re-annotation: F1 0.9739 (TP 4743, FP 153, FN 101). Forty-seven TransVLM segments could not be used as transitions.

**Clean TinyCut S provenance.** An older TriCut+BBC model was trained on BBC episodes 1 and 3 to 8 and validated on 9. The repository does not document the training videos of the shipped Clean TinyCut S, so exposure to BBC cannot be ruled out for configurations 10, 10b and 11. Episodes 2, 10 and 11 are therefore also reported separately.

## 3. Point metrics

### RAI

| Configuration | TP | FP | FN | Precision | Recall | F1 | Macro F1 | Hard recall | Gradual recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AutoShot Raw | 927 | 118 | 50 | 0.8871 | 0.9488 | 0.9169 | 0.9052 | 0.986 | 0.843 |
| AutoShot Hysteresis | 927 | 115 | 50 | 0.8896 | 0.9488 | 0.9183 | 0.9070 | 0.986 | 0.843 |
| AutoShot + C++ SBDV2 | 876 | 86 | 101 | 0.9106 | 0.8966 | 0.9036 | 0.8870 | 0.979 | 0.661 |
| AutoShot + Legacy Python | 868 | 100 | 109 | 0.8967 | 0.8884 | 0.8925 | 0.8771 | 0.988 | 0.606 |
| AutoShot + Frozen B3 | 883 | 111 | 94 | 0.8883 | 0.9038 | 0.8960 | 0.8779 | 0.990 | 0.657 |
| AutoShot + Frozen B3 + Frozen X6 | 883 | 111 | 94 | 0.8883 | 0.9038 | 0.8960 | 0.8779 | 0.990 | 0.657 |
| OmniShotCut v1.5 Raw | 933 | 280 | 44 | 0.7692 | 0.9550 | 0.8521 | 0.8434 | 0.986 | 0.866 |
| OmniShotCut v1.5 + C++ SBDV2 | 911 | 201 | 66 | 0.8192 | 0.9324 | 0.8722 | 0.8670 | 0.976 | 0.807 |
| OmniShotCut v1.5 + Legacy Python | 917 | 198 | 60 | 0.8224 | 0.9386 | 0.8767 | 0.8725 | 0.986 | 0.803 |
| Clean TinyCut S Raw | 897 | 213 | 80 | 0.8081 | 0.9181 | 0.8596 | 0.8381 | 0.985 | 0.728 |
| Clean TinyCut S (close=3 decoder) | 897 | 189 | 80 | 0.8260 | 0.9181 | 0.8696 | 0.8479 | 0.985 | 0.728 |
| Clean TinyCut S + C++ SBDV2 | 886 | 182 | 91 | 0.8296 | 0.9069 | 0.8665 | 0.8473 | 0.976 | 0.709 |

### BBC (11)

| Configuration | TP | FP | FN | Precision | Recall | F1 | Macro F1 | Hard recall | Gradual recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AutoShot Raw | 4505 | 99 | 339 | 0.9785 | 0.9300 | 0.9536 | 0.9496 | 0.941 | 0.566 |
| AutoShot Hysteresis | 4501 | 97 | 343 | 0.9789 | 0.9292 | 0.9534 | 0.9493 | 0.940 | 0.559 |
| AutoShot + C++ SBDV2 | 4347 | 71 | 497 | 0.9839 | 0.8974 | 0.9387 | 0.9348 | 0.908 | 0.537 |
| AutoShot + Legacy Python | 4468 | 95 | 376 | 0.9792 | 0.9224 | 0.9499 | 0.9469 | 0.931 | 0.625 |
| AutoShot + Frozen B3 | 4490 | 87 | 354 | 0.9810 | 0.9269 | 0.9532 | 0.9502 | 0.938 | 0.537 |
| AutoShot + Frozen B3 + Frozen X6 | 4490 | 86 | 354 | 0.9812 | 0.9269 | 0.9533 | 0.9504 | 0.938 | 0.537 |
| OmniShotCut v1.5 Raw | 4750 | 196 | 94 | 0.9604 | 0.9806 | 0.9704 | 0.9700 | 0.986 | 0.779 |
| OmniShotCut v1.5 + C++ SBDV2 | 4495 | 68 | 349 | 0.9851 | 0.9280 | 0.9557 | 0.9555 | 0.935 | 0.684 |
| OmniShotCut v1.5 + Legacy Python | 4595 | 87 | 249 | 0.9814 | 0.9486 | 0.9647 | 0.9639 | 0.956 | 0.684 |
| Clean TinyCut S Raw | 4631 | 227 | 213 | 0.9533 | 0.9560 | 0.9546 | 0.9543 | 0.969 | 0.507 |
| Clean TinyCut S (close=3 decoder) | 4630 | 193 | 214 | 0.9600 | 0.9558 | 0.9579 | 0.9574 | 0.969 | 0.507 |
| Clean TinyCut S + C++ SBDV2 | 4445 | 142 | 399 | 0.9690 | 0.9176 | 0.9426 | 0.9419 | 0.929 | 0.507 |

### BBC {2,10,11}

| Configuration | TP | FP | FN | Precision | Recall | F1 | Macro F1 | Hard recall | Gradual recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AutoShot Raw | 1138 | 33 | 83 | 0.9718 | 0.9320 | 0.9515 | 0.9503 | 0.957 | 0.507 |
| AutoShot Hysteresis | 1137 | 33 | 84 | 0.9718 | 0.9312 | 0.9511 | 0.9498 | 0.957 | 0.493 |
| AutoShot + C++ SBDV2 | 1094 | 25 | 127 | 0.9777 | 0.8960 | 0.9350 | 0.9330 | 0.922 | 0.464 |
| AutoShot + Legacy Python | 1145 | 36 | 76 | 0.9695 | 0.9378 | 0.9534 | 0.9521 | 0.957 | 0.623 |
| AutoShot + Frozen B3 | 1124 | 33 | 97 | 0.9715 | 0.9206 | 0.9453 | 0.9442 | 0.948 | 0.464 |
| AutoShot + Frozen B3 + Frozen X6 | 1124 | 32 | 97 | 0.9723 | 0.9206 | 0.9457 | 0.9447 | 0.948 | 0.464 |
| OmniShotCut v1.5 Raw | 1186 | 59 | 35 | 0.9526 | 0.9713 | 0.9619 | 0.9612 | 0.984 | 0.754 |
| OmniShotCut v1.5 + C++ SBDV2 | 1122 | 17 | 99 | 0.9851 | 0.9189 | 0.9508 | 0.9495 | 0.935 | 0.652 |
| OmniShotCut v1.5 + Legacy Python | 1159 | 28 | 62 | 0.9764 | 0.9492 | 0.9626 | 0.9617 | 0.966 | 0.667 |
| Clean TinyCut S Raw | 1141 | 66 | 80 | 0.9453 | 0.9345 | 0.9399 | 0.9391 | 0.966 | 0.406 |
| Clean TinyCut S (close=3 decoder) | 1141 | 62 | 80 | 0.9485 | 0.9345 | 0.9414 | 0.9406 | 0.966 | 0.406 |
| Clean TinyCut S + C++ SBDV2 | 1095 | 46 | 126 | 0.9597 | 0.8968 | 0.9272 | 0.9254 | 0.926 | 0.406 |

## 4. Paired comparisons with each detector's own raw output

ΔF1 is the configuration minus its reference. Intervals are a paired percentile bootstrap over videos (5,000 resamples). p is the exact paired sign-flip test, and Holm correction is applied over the comparisons with raw output.

### RAI

| Configuration | Reference | ΔF1 | 95% CI | p (sign-flip) | p (Holm) | Videos better / equal / worse |
|---|---:|---:|---:|---:|---:|---:|
| AutoShot Hysteresis | AutoShot Raw | +0.0014 | +0.0000 to +0.0031 | 0.2500 | 1.0000 | 3 / 7 / 0 |
| AutoShot + C++ SBDV2 | AutoShot Raw | −0.0134 | −0.0509 to +0.0140 | 0.5078 | 1.0000 | 4 / 2 / 4 |
| AutoShot + Legacy Python | AutoShot Raw | −0.0244 | −0.0727 to +0.0104 | 0.4648 | 1.0000 | 5 / 0 / 5 |
| AutoShot + Frozen B3 | AutoShot Raw | −0.0209 | −0.0565 to +0.0024 | 0.2305 | 1.0000 | 3 / 1 / 6 |
| AutoShot + Frozen B3 + Frozen X6 | AutoShot Raw | −0.0209 | −0.0565 to +0.0024 | 0.2305 | 1.0000 | 3 / 1 / 6 |
| OmniShotCut v1.5 + C++ SBDV2 | OmniShotCut v1.5 Raw | +0.0201 | +0.0031 to +0.0405 | 0.0566 | 0.3965 | 8 / 0 / 2 |
| OmniShotCut v1.5 + Legacy Python | OmniShotCut v1.5 Raw | +0.0246 | +0.0080 to +0.0448 | 0.0234 | 0.1875 | 7 / 0 / 3 |
| Clean TinyCut S (close=3 decoder) | Clean TinyCut S Raw | +0.0100 | +0.0027 to +0.0193 | 0.0156 | 0.1406 | 7 / 3 / 0 |
| Clean TinyCut S + C++ SBDV2 | Clean TinyCut S Raw | +0.0069 | −0.0005 to +0.0171 | 0.1445 | 0.8672 | 6 / 1 / 3 |
| AutoShot + Frozen B3 + Frozen X6 | AutoShot + Frozen B3 | +0.0000 | +0.0000 to +0.0000 | 1.0000 | not included | 0 / 10 / 0 |

### BBC (11)

| Configuration | Reference | ΔF1 | 95% CI | p (sign-flip) | p (Holm) | Videos better / equal / worse |
|---|---:|---:|---:|---:|---:|---:|
| AutoShot Hysteresis | AutoShot Raw | −0.0002 | −0.0009 to +0.0004 | 0.5000 | 1.0000 | 1 / 7 / 3 |
| AutoShot + C++ SBDV2 | AutoShot Raw | −0.0150 | −0.0207 to −0.0096 | 0.0010 | 0.0088 | 0 / 0 / 11 |
| AutoShot + Legacy Python | AutoShot Raw | −0.0037 | −0.0088 to +0.0010 | 0.3047 | 1.0000 | 7 / 0 / 4 |
| AutoShot + Frozen B3 | AutoShot Raw | −0.0005 | −0.0046 to +0.0051 | 0.8721 | 1.0000 | 4 / 0 / 7 |
| AutoShot + Frozen B3 + Frozen X6 | AutoShot Raw | −0.0004 | −0.0045 to +0.0052 | 0.8975 | 1.0000 | 4 / 0 / 7 |
| OmniShotCut v1.5 + C++ SBDV2 | OmniShotCut v1.5 Raw | −0.0147 | −0.0242 to −0.0059 | 0.0088 | 0.0615 | 1 / 0 / 10 |
| OmniShotCut v1.5 + Legacy Python | OmniShotCut v1.5 Raw | −0.0056 | −0.0156 to +0.0016 | 0.2666 | 1.0000 | 5 / 0 / 6 |
| Clean TinyCut S (close=3 decoder) | Clean TinyCut S Raw | +0.0032 | +0.0021 to +0.0045 | 0.0010 | 0.0088 | 11 / 0 / 0 |
| Clean TinyCut S + C++ SBDV2 | Clean TinyCut S Raw | −0.0120 | −0.0198 to −0.0048 | 0.0088 | 0.0615 | 2 / 0 / 9 |
| AutoShot + Frozen B3 + Frozen X6 | AutoShot + Frozen B3 | +0.0001 | +0.0000 to +0.0003 | 1.0000 | not included | 1 / 10 / 0 |

### BBC {2,10,11}

| Configuration | Reference | ΔF1 | 95% CI | p (sign-flip) | p (Holm) | Videos better / equal / worse |
|---|---:|---:|---:|---:|---:|---:|
| AutoShot Hysteresis | AutoShot Raw | −0.0004 | −0.0014 to +0.0000 | 1.0000 | 1.0000 | 0 / 2 / 1 |
| AutoShot + C++ SBDV2 | AutoShot Raw | −0.0165 | −0.0226 to −0.0083 | 0.2500 | 1.0000 | 0 / 0 / 3 |
| AutoShot + Legacy Python | AutoShot Raw | +0.0019 | +0.0004 to +0.0027 | 0.2500 | 1.0000 | 3 / 0 / 0 |
| AutoShot + Frozen B3 | AutoShot Raw | −0.0062 | −0.0095 to −0.0017 | 0.2500 | 1.0000 | 0 / 0 / 3 |
| AutoShot + Frozen B3 + Frozen X6 | AutoShot Raw | −0.0058 | −0.0082 to −0.0017 | 0.2500 | 1.0000 | 0 / 0 / 3 |
| OmniShotCut v1.5 + C++ SBDV2 | OmniShotCut v1.5 Raw | −0.0110 | −0.0277 to −0.0023 | 0.2500 | 1.0000 | 0 / 0 / 3 |
| OmniShotCut v1.5 + Legacy Python | OmniShotCut v1.5 Raw | +0.0007 | −0.0044 to +0.0037 | 1.0000 | 1.0000 | 2 / 0 / 1 |
| Clean TinyCut S (close=3 decoder) | Clean TinyCut S Raw | +0.0016 | +0.0013 to +0.0020 | 0.2500 | 1.0000 | 3 / 0 / 0 |
| Clean TinyCut S + C++ SBDV2 | Clean TinyCut S Raw | −0.0127 | −0.0192 to −0.0042 | 0.2500 | 1.0000 | 0 / 0 / 3 |
| AutoShot + Frozen B3 + Frozen X6 | AutoShot + Frozen B3 | +0.0004 | +0.0000 to +0.0013 | 1.0000 | not included | 1 / 2 / 0 |

With three videos the smallest possible sign-flip p is 0.25, so the subset table cannot show significance.

## 5. AutoShot Raw against OmniShotCut v1.5 Raw

This comparison was added after the benchmark results had been seen (post hoc). ΔF1 is OmniShotCut minus AutoShot. The file is [`results/autoshot_vs_omni_paired.csv`](results/autoshot_vs_omni_paired.csv); it uses `sbdlab.stats.paired_bootstrap` and `xd_metrics.exact_sign_flip` on the per-video counts.

| Dataset | ΔF1 | 95% CI | p (sign-flip) | Videos better / equal / worse |
|---|---:|---:|---:|---:|
| RAI | −0.0649 | −0.1245 to −0.0161 | 0.0156 | 1 / 1 / 8 |
| BBC | +0.0167 | +0.0024 to +0.0428 | 0.0283 | 8 / 0 / 3 |

The two datasets point in opposite directions. The p-values are not corrected for the other detector comparisons one could make, so read them as tendencies.

### BBC episode 8 (`bbc_08`, *Ocean Deep*)

| Configuration | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|
| AutoShot Raw | 275 | 3 | 134 | 0.8006 |
| AutoShot + Frozen B3 | 292 | 4 | 117 | 0.8284 |
| OmniShotCut v1.5 Raw | 401 | 28 | 8 | 0.9570 |

The drop on this episode comes from AutoShot itself, which misses 134 of 409 transitions. B3 recovers 17 of them (+0.0278 F1). Without episode 8, pooled BBC F1 is 0.9656 for AutoShot and 0.9716 for OmniShotCut. The episode is about the deep ocean, so dark footage is a likely cause of the misses. This has not been checked: no frames were inspected and brightness was not compared with the errors.

### RAI videos 9 and 10

Every detector reports many false cuts and misses nothing on these two videos. They hold 175 of OmniShotCut's 280 false cuts on RAI. The frames and labels have not been inspected, so the cause is unknown.

## 6. Gradual-transition localisation

Mean IoU and boundary errors are over the gradual transitions that the point matching found, so the set differs between methods.

### RAI

| Method | Gradual found | Mean IoU | IoU ≥ 0.5 | Median start / end error (frames) | Reported as a single cut |
|---|---:|---:|---:|---:|---:|
| AutoShot Raw | 214 / 254 | 0.019 | 0.000 | 9 / 10 | 0.659 |
| AutoShot Hysteresis | 214 / 254 | 0.076 | 0.005 | 9 / 9 | 0.290 |
| AutoShot + C++ SBDV2 | 168 / 254 | 0.014 | 0.000 | 8 / 9 | 0.738 |
| AutoShot + Legacy Python | 154 / 254 | 0.018 | 0.000 | 7 / 10 | 0.695 |
| B3 (native spans) | 167 / 254 | 0.013 | 0.000 | 8 / 9 | 0.760 |
| B3 + X6 (learned spans) | 167 / 254 | 0.178 | 0.048 | 6 / 7 | 0.299 |
| OmniShotCut v1.5 Raw | 220 / 254 | 0.585 | 0.655 | 0 / 1 | 0.282 |
| OmniShotCut v1.5 + C++ SBDV2 | 205 / 254 | 0.609 | 0.683 | 0 / 1 | 0.263 |
| OmniShotCut v1.5 + Legacy Python | 204 / 254 | 0.608 | 0.681 | 0 / 1 | 0.260 |
| Clean TinyCut S Raw | 185 / 254 | 0.484 | 0.481 | 1 / 5 | 0.238 |
| Clean TinyCut S (close=3 decoder) | 185 / 254 | 0.518 | 0.535 | 1 / 4 | 0.232 |
| Clean TinyCut S + C++ SBDV2 | 180 / 254 | 0.496 | 0.494 | 0 / 5 | 0.228 |

### BBC (11)

| Method | Gradual found | Mean IoU | IoU ≥ 0.5 | Median start / end error (frames) | Reported as a single cut |
|---|---:|---:|---:|---:|---:|
| AutoShot Raw | 77 / 136 | 0.008 | 0.000 | 0 / 1 | 0.818 |
| AutoShot Hysteresis | 76 / 136 | 0.035 | 0.000 | 0 / 1 | 0.684 |
| AutoShot + C++ SBDV2 | 73 / 136 | 0.008 | 0.000 | 0 / 1 | 0.836 |
| AutoShot + Legacy Python | 85 / 136 | 0.027 | 0.012 | 2 / 2 | 0.765 |
| B3 (native spans) | 73 / 136 | 0.019 | 0.014 | 0 / 1 | 0.808 |
| B3 + X6 (learned spans) | 73 / 136 | 0.060 | 0.041 | 0 / 1 | 0.685 |
| OmniShotCut v1.5 Raw | 106 / 136 | 0.185 | 0.160 | 1 / 13 | 0.519 |
| OmniShotCut v1.5 + C++ SBDV2 | 93 / 136 | 0.202 | 0.172 | 0 / 2 | 0.505 |
| OmniShotCut v1.5 + Legacy Python | 93 / 136 | 0.218 | 0.194 | 0 / 3 | 0.473 |
| Clean TinyCut S Raw | 69 / 136 | 0.071 | 0.072 | 0 / 1 | 0.797 |
| Clean TinyCut S (close=3 decoder) | 69 / 136 | 0.084 | 0.087 | 0 / 1 | 0.768 |
| Clean TinyCut S + C++ SBDV2 | 69 / 136 | 0.071 | 0.072 | 0 / 1 | 0.797 |

### BBC {2,10,11}

| Method | Gradual found | Mean IoU | IoU ≥ 0.5 | Median start / end error (frames) | Reported as a single cut |
|---|---:|---:|---:|---:|---:|
| AutoShot Raw | 35 / 69 | 0.010 | 0.000 | 5 / 5 | 0.771 |
| AutoShot Hysteresis | 34 / 69 | 0.050 | 0.000 | 4 / 3.5 | 0.500 |
| AutoShot + C++ SBDV2 | 32 / 69 | 0.010 | 0.000 | 5 / 5 | 0.781 |
| AutoShot + Legacy Python | 43 / 69 | 0.032 | 0.000 | 10 / 6 | 0.674 |
| B3 (native spans) | 32 / 69 | 0.019 | 0.000 | 4 / 5.5 | 0.719 |
| B3 + X6 (learned spans) | 32 / 69 | 0.076 | 0.031 | 2 / 4 | 0.500 |
| OmniShotCut v1.5 Raw | 52 / 69 | 0.251 | 0.212 | 3 / 21.5 | 0.365 |
| OmniShotCut v1.5 + C++ SBDV2 | 45 / 69 | 0.286 | 0.244 | 2 / 7 | 0.333 |
| OmniShotCut v1.5 + Legacy Python | 46 / 69 | 0.297 | 0.261 | 2 / 11.5 | 0.304 |
| Clean TinyCut S Raw | 28 / 69 | 0.108 | 0.107 | 0 / 4 | 0.607 |
| Clean TinyCut S (close=3 decoder) | 28 / 69 | 0.108 | 0.107 | 0 / 4 | 0.607 |
| Clean TinyCut S + C++ SBDV2 | 28 / 69 | 0.108 | 0.107 | 0 / 4 | 0.607 |

### Frozen X6 against B3 (same keep decisions, learned spans)

| Statistic | B3 | B3 + X6 | Δ | 95% CI |
|---|---:|---:|---:|---:|
| RAI: mean IoU | 0.013 | 0.178 | +0.1648 | +0.0637 to +0.2711 |
| RAI: share IoU >= 0.5 | 0.000 | 0.048 | +0.0479 | +0.0000 to +0.1135 |
| RAI: mean boundary error (frames) | 10.129 | 8.766 | −1.3623 | −2.0786 to −0.6127 |
| BBC (11): mean IoU | 0.019 | 0.060 | +0.0407 | +0.0161 to +0.0633 |
| BBC (11): share IoU >= 0.5 | 0.014 | 0.041 | +0.0274 | +0.0000 to +0.0645 |
| BBC (11): mean boundary error (frames) | 17.459 | 16.986 | −0.4726 | −0.7528 to −0.1667 |
| BBC {2,10,11}: mean IoU | 0.019 | 0.076 | +0.0574 | +0.0158 to +0.0788 |
| BBC {2,10,11}: share IoU >= 0.5 | 0.000 | 0.031 | +0.0312 | +0.0000 to +0.0909 |
| BBC {2,10,11}: mean boundary error (frames) | 28.281 | 27.438 | −0.8438 | −1.2727 to −0.4000 |

On SHOT200 out of fold, X6 raised the mean gradual IoU from 0.115 to 0.297. The gain is smaller on RAI and much smaller on BBC.

X6 never changes a keep or drop decision. Two learned spans that overlap can still make the scene builder skip one kept transition. This happened once, in BBC episode 2, which is why B3 has 87 false cuts and B3 + X6 has 86 on BBC.

## 7. Segment metrics (TransVLM scorer)

The mean over TransVLM's tolerance sweep: case-level (segment) F1, time-level (frame) F1 and mean absolute boundary error in seconds, against the official labels and against TransVLM's re-annotation. The files also hold the Round 2 variant of the official labels and point metrics on the TransVLM labels.

### RAI

| Method | Official: segment F1 | Official: frame F1 | Official: mABE (s) | TransVLM: segment F1 | TransVLM: frame F1 | TransVLM: mABE (s) |
|---|---:|---:|---:|---:|---:|---:|
| AutoShot Raw | 0.922 | 0.704 | 0.124 | 0.911 | 0.650 | 0.147 |
| AutoShot Hysteresis | 0.922 | 0.720 | 0.119 | 0.911 | 0.664 | 0.143 |
| AutoShot + C++ SBDV2 | 0.909 | 0.685 | 0.102 | 0.891 | 0.624 | 0.125 |
| AutoShot + Legacy Python | 0.901 | 0.678 | 0.097 | 0.888 | 0.621 | 0.118 |
| AutoShot + Frozen B3 | 0.902 | 0.682 | 0.101 | 0.891 | 0.626 | 0.124 |
| AutoShot + Frozen B3 + Frozen X6 | 0.902 | 0.708 | 0.090 | 0.891 | 0.650 | 0.115 |
| OmniShotCut v1.5 Raw | 0.895 | 0.729 | 0.176 | 0.892 | 0.686 | 0.295 |
| OmniShotCut v1.5 + C++ SBDV2 | 0.912 | 0.764 | 0.159 | 0.901 | 0.712 | 0.267 |
| OmniShotCut v1.5 + Legacy Python | 0.917 | 0.765 | 0.168 | 0.906 | 0.712 | 0.272 |
| Clean TinyCut S Raw | 0.885 | 0.765 | 0.065 | 0.884 | 0.720 | 0.103 |
| Clean TinyCut S (close=3 decoder) | 0.887 | 0.766 | 0.063 | 0.886 | 0.721 | 0.101 |
| Clean TinyCut S + C++ SBDV2 | 0.891 | 0.769 | 0.063 | 0.886 | 0.718 | 0.099 |

### BBC (11)

| Method | Official: segment F1 | Official: frame F1 | Official: mABE (s) | TransVLM: segment F1 | TransVLM: frame F1 | TransVLM: mABE (s) |
|---|---:|---:|---:|---:|---:|---:|
| AutoShot Raw | 0.957 | 0.857 | 0.017 | 0.949 | 0.759 | 0.062 |
| AutoShot Hysteresis | 0.957 | 0.856 | 0.017 | 0.949 | 0.760 | 0.062 |
| AutoShot + C++ SBDV2 | 0.942 | 0.842 | 0.017 | 0.934 | 0.745 | 0.062 |
| AutoShot + Legacy Python | 0.954 | 0.854 | 0.020 | 0.947 | 0.757 | 0.065 |
| AutoShot + Frozen B3 | 0.957 | 0.857 | 0.017 | 0.949 | 0.759 | 0.063 |
| AutoShot + Frozen B3 + Frozen X6 | 0.957 | 0.857 | 0.017 | 0.949 | 0.760 | 0.062 |
| OmniShotCut v1.5 Raw | 0.980 | 0.820 | 0.100 | 0.969 | 0.745 | 0.151 |
| OmniShotCut v1.5 + C++ SBDV2 | 0.961 | 0.809 | 0.092 | 0.951 | 0.733 | 0.141 |
| OmniShotCut v1.5 + Legacy Python | 0.970 | 0.820 | 0.088 | 0.960 | 0.742 | 0.142 |
| Clean TinyCut S Raw | 0.963 | 0.855 | 0.021 | 0.955 | 0.761 | 0.065 |
| Clean TinyCut S (close=3 decoder) | 0.964 | 0.854 | 0.021 | 0.956 | 0.760 | 0.065 |
| Clean TinyCut S + C++ SBDV2 | 0.948 | 0.842 | 0.021 | 0.941 | 0.748 | 0.064 |

### BBC {2,10,11}

| Method | Official: segment F1 | Official: frame F1 | Official: mABE (s) | TransVLM: segment F1 | TransVLM: frame F1 | TransVLM: mABE (s) |
|---|---:|---:|---:|---:|---:|---:|
| AutoShot Raw | 0.957 | 0.787 | 0.044 | 0.954 | 0.682 | 0.086 |
| AutoShot Hysteresis | 0.957 | 0.787 | 0.043 | 0.953 | 0.684 | 0.084 |
| AutoShot + C++ SBDV2 | 0.940 | 0.770 | 0.042 | 0.936 | 0.666 | 0.083 |
| AutoShot + Legacy Python | 0.960 | 0.793 | 0.054 | 0.956 | 0.688 | 0.095 |
| AutoShot + Frozen B3 | 0.951 | 0.782 | 0.045 | 0.947 | 0.677 | 0.088 |
| AutoShot + Frozen B3 + Frozen X6 | 0.951 | 0.785 | 0.044 | 0.947 | 0.680 | 0.087 |
| OmniShotCut v1.5 Raw | 0.974 | 0.787 | 0.157 | 0.970 | 0.699 | 0.202 |
| OmniShotCut v1.5 + C++ SBDV2 | 0.955 | 0.766 | 0.143 | 0.948 | 0.676 | 0.183 |
| OmniShotCut v1.5 + Legacy Python | 0.969 | 0.778 | 0.136 | 0.962 | 0.688 | 0.182 |
| Clean TinyCut S Raw | 0.950 | 0.779 | 0.050 | 0.948 | 0.679 | 0.087 |
| Clean TinyCut S (close=3 decoder) | 0.950 | 0.779 | 0.050 | 0.948 | 0.679 | 0.087 |
| Clean TinyCut S + C++ SBDV2 | 0.934 | 0.766 | 0.050 | 0.931 | 0.665 | 0.085 |

## 8. Runtime and memory

Milliseconds per 1,000 frames, measured in Google Colab with a GPU runtime (the networks used the GPU; verifiers run on the CPU). "Peak RSS added" is the growth of process memory during the stage. These are research-code timings, not application latency.

| Stage | RAI ms/1k frames | BBC ms/1k frames | RAI peak RSS added (MB) | BBC peak RSS added (MB) |
|---|---:|---:|---:|---:|
| Decode to 48x27 | 2,530.54 | 1,194.10 | 0 | 0 |
| AutoShot network | 1,339.00 | 1,454.06 | 56 | 274 |
| OmniShotCut v1.5 decode | 2,592.09 | 1,330.88 | 0 | 0 |
| OmniShotCut v1.5 network | 728.82 | 806.72 | 705 | 2746 |
| TinyCut features and network | 602.82 | 670.57 | 433 | 655 |
| Decoder: AutoShot Raw | 0.32 | 0.36 | 0 | 0 |
| Decoder: AutoShot Hysteresis | 0.52 | 0.56 | 0 | 0 |
| Verifier: AutoShot + C++ SBDV2 | 1.42 | 1.27 | 49 | 198 |
| Verifier: AutoShot + Legacy Python | 80.73 | 86.99 | 34 | 215 |
| Verifier (features + B3): AutoShot + Frozen B3 | 68.00 | 61.56 | 0 | 59 |
| Span step only (13 features + X6): AutoShot + Frozen B3 + Frozen X6 | 596.46 | 639.95 | 6 | 519 |
| Decoder: OmniShotCut v1.5 Raw | 0.01 | 0.01 | 0 | 0 |
| Verifier: OmniShotCut v1.5 + C++ SBDV2 | 1.40 | 1.19 | 0 | 0 |
| Verifier: OmniShotCut v1.5 + Legacy Python | 118.58 | 118.53 | 0 | 168 |
| Decoder: Clean TinyCut S Raw | 0.04 | 0.03 | 0 | 0 |
| Decoder: Clean TinyCut S (close=3 decoder) | 0.04 | 0.02 | 0 | 0 |
| Verifier: Clean TinyCut S + C++ SBDV2 | 1.30 | 1.03 | 0 | 0 |

The C++ verifier costs about 1 to 1.4 ms per 1,000 frames, the Python verifiers 81 to 119 ms and B3 (features and verification) 62 to 68 ms. The X6 span step costs about 600 to 640 ms.

Native C++ SBDV2 check on the longest video of each set (both modes returned the same shots):

| Video | Frames | Mode | Seconds | Peak RSS (MB) |
|---|---:|---|---:|---:|
| RAI video 6 | 15,000 | RAM | 0.018 | 24 |
| RAI video 6 | 15,000 | streaming | 0.027 | 60 |
| BBC episode 6 | 73,985 | RAM | 0.120 | 204 |
| BBC episode 6 | 73,985 | streaming | 0.180 | 279 |

## 9. Why the SHOT200 verifiers do not reliably transfer

These are readings of the results. They have not been tested by separate experiments.

* **A verifier has to remove more false cuts than real ones.** It helped where the detector made many false cuts (OmniShotCut on SHOT200 out of fold, and on RAI, where the RAI gain does not survive Holm). It hurt where the detector was already precise. On RAI, AutoShot's gradual recall fell from 84.3% to 60.6%–66.1% with a verifier. On BBC all three detectors lost F1 with a verifier; AutoShot + C++ was worse on 11 of 11 episodes (Holm p = 0.0088).
* **Gradual transitions are much longer.** The median number of frames between the two shots is 3 on SHOT200, 19 on RAI and 40 on BBC. This probably explains part of the lost verifier recall and why X6's gain shrinks on long dissolves.
* **Videos are far longer than SHOT200 clips.** Features that describe the whole video and B3's limit of 40 rescue peaks were set on clips of about 1,000 frames. RAI videos have about 15,000 frames and BBC episodes about 73,000.
* **One post-processing change helped on both datasets:** TinyCut's `close=3` decoder, +0.0100 on RAI (not significant after Holm) and +0.0032 on BBC (11 of 11 episodes, Holm p = 0.0088), subject to the BBC provenance caveat.

## 10. Limits

* 10 and 11 videos are few units, so intervals are wide.
* The third-party detectors' training videos were not audited for RAI or BBC footage.
* X6 refits are sensitive to last-digit differences in features between machines, so the committed frozen file is used and never refitted.
* None of this is the planned held-out test on newly collected videos.

## Frozen artifacts

| Artifact | SHA-256 |
|---|---|
| B3 verifier | `d347333f1bbc24deee62910ae0430c440951ca63ee114c2ee475e373a9daa9a3` |
| X6 span post-processor | `5537c5849ea8bebc9d40ccb7fdd10fe1ed539eff82279d7a534ffa7ba924c32a` |
| C++ SBDV2 `generic_local.sbdm` | `2d939badcbd1f8b1d85659b4187a746ce73211a4018b8721ee28689b7f2ce89d` |

The hashes of the detector checkpoints and of the label files are in `results/*/*_results.json`. To reproduce, see [README.md](README.md).
