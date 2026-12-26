# Cross-dataset evaluation: RAI and BBC Planet Earth

Zero-shot evaluation of every detector and verifier version of this project on two public benchmarks. Every weight, threshold, decoder and span
model is frozen from SHOT200. Nothing is trained, chosen or tuned on RAI or BBC, and nothing outside this folder is changed.

**Status: both benchmarks have been run. See [REPORT.md](REPORT.md) for the findings and [results/](results/) for the result files.**

## Run order

| Notebook | Runtime | Does |
|---|---|---|
| `notebooks/01_Freeze_X6_and_Verify_B3_X6_SHOT200.ipynb` | CPU | reproduces the published out-of-fold B3 numbers exactly, checks the frozen X6, shows how far an X6 refit moves on this machine (optional for 02 and 03) |
| `notebooks/02_RAI_CrossDataset_Benchmark.ipynb` | GPU | 10 RAI videos |
| `notebooks/03_BBC_CrossDataset_Benchmark.ipynb` | GPU | 11 BBC episodes, plus episodes 2, 10 and 11 separately |

Each notebook lists its Drive paths in cell 2 and stops if one is missing. Notebooks 02 and 03 resume after a disconnect.

## Configurations

| # | Configuration | Frozen setting |
|---|---|---|
| 1 | AutoShot Raw | p > 0.296 |
| 2 | AutoShot Hysteresis | E05: low 0.05, high 0.30 |
| 3 | AutoShot + C++ SBDV2 | `generic_local.sbdm`, keep 0.40 |
| 4 | AutoShot + Legacy Python | `verifier_v15_idea12.joblib` |
| 5 | AutoShot + Frozen B3 | keep 0.40 |
| 6 | AutoShot + Frozen B3 + Frozen X6 | same keep decisions as 5, learned spans |
| 7 | OmniShotCut v1.5 Raw | `General` ranges, inclusive ends |
| 8, 9 | OmniShotCut v1.5 + C++, + Legacy Python | keep 0.40; `omni_verifier_v15.joblib` |
| 10, 10b | Clean TinyCut S Raw | official decoder (`close=2`); E06 variant (`close=3`) |
| 11 | Clean TinyCut S + C++ SBDV2 | official decoder, keep 0.40 |

## Files

- `x6_postprocessor.py`, `freeze_x6_postprocessor.py`: the standalone X6 span step and the script that freezes it, separately from B3
- `frozen_x6/`: the frozen X6 file and its manifest, fitted on the cached feature values of the published `r04` run, which reproduce `r04` exactly
- `shot200_tables.py`: SHOT200 tables, the X6 fit and the reproduction of `e04b` and `r04`
- `xd_longvideo.py`: chunked replays of the feature code for 50-minute videos
- `xd_labels.py`: RAI, BBC and TransVLM label parsers, alignment gate
- `xd_media.py`, `xd_detectors.py`, `xd_methods.py`: downloads and decoding, base detectors, frozen configurations
- `xd_metrics.py`, `xd_benchmark.py`, `xd_colab.py`, `xd_env.py`: metrics and exports, resumable runner, Drive staging, hashes and guards
- `build_notebooks.py`: source of the three notebooks (edit there, then run it)

## Conventions

- Scenes are zero-based with inclusive ends. A transition `(a, b)` has `a` = last old frame and `b` = first new frame.
- BBC videos and shot labels are downloaded from Zenodo record 14865504 and md5-checked. No Drive copy of the labels is needed.
- BBC labels are zero-based and inclusive. Three pairs of shots share one frame and are read as hard cuts.
- RAI shot labels come from the Imagelab Shot Detector package (`<archive number>_gt.txt`, zero-based, inclusive). The page's "RAI dataset" zip only has scene
  annotations. 977 transitions: 723 hard, 254 gradual. Two rows with typing errors are corrected (videos 4 and 8) and eight empty shots in video 1 are
  removed; `RAI_CORRECTIONS` in `xd_labels.py` has the rows and the evidence.
- A run stops if the labels agree with TransVLM's at less than F1 0.70, or if hard cuts do not line up with picture changes. On the real files the agreement
  is F1 0.926 on RAI, and the largest picture change falls exactly on the labelled frame for 720 of 723 RAI hard cuts and 331 of 343 in BBC episode 10.
- TransVLM writes a hard cut as a one-frame segment. Its scorer therefore gets `[a/25, b/25]` for predictions and for the official labels. The `official_r2_*`
  columns repeat the official labels with the zero-length hard cuts used in Round 2. On BBC hard cuts TransVLM's start frame varies by one frame.

## Known limits

- 10 and 11 videos are few units. The smallest possible sign-flip p is 0.002 (RAI), 0.001 (BBC) and 0.25 (three episodes).
- B3 proposes at most 40 rescue peaks per video and some features describe the whole video. Both were set on short clips and are kept frozen.
- X6 refits are not portable. Its published row is reproduced exactly from the cached `r04` features, but a refit on features recomputed in Colab gave
  0.330 instead of 0.321 for the share of gradual cuts with IoU >= 0.5 (mean IoU 0.2974 instead of 0.2971). Changes in the last digit of the features are
  enough to change the fitted trees. The benchmarks therefore use the committed file and never refit.
- X6 never changes a keep or drop decision, but two learned spans that overlap make the scene builder skip one. The count is in `*_b3_details.csv`.
- The training videos of the shipped Clean TinyCut S are not documented in this repository, so exposure to BBC cannot be ruled out for rows 10, 10b and 11.
- The chunked replays are bit-identical to the original code, except two whole-video statistics and TinyCut's cumulative sums (differences of rounding size).

## Tests

```bash
cp -r third_party/sbdv2 /tmp/sbdv2_build && (cd /tmp/sbdv2_build && OUT=linux_bin bash build.sh)
pip install --no-deps "git+https://github.com/heygen-com/TransVLM@21cf65a#subdirectory=evaluation"
SBDV2_LIB=/tmp/sbdv2_build/linux_bin/libsbdv.so python -m pytest research/cross_dataset_eval/tests
```

`SBD_RESEARCH_DATA` (SHOT200 data), `RAI_GT_DIR` and `BBC_GT_DIR` (the official label files) enable the checks on real data.
