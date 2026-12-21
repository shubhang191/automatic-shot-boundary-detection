# Research: improving the existing shot boundary detection methods

This folder is an isolated research workspace. Nothing in it is imported by the application, packaged by
`scripts/package_portable.py` (which uses the explicit `distribution_files.json` allowlist) or collected by the
repository's test run (`pyproject.toml` sets `testpaths = ["tests"]`). No tracked file outside this folder was changed.

Read **[REPORT.md](REPORT.md)** for the audit, the measured results, the ranked opportunities and the roadmap.

## Layout

| Path | What it is |
|---|---|
| `sbdlab/` | Small research library: the official scorer (plus ignore-span scoring), grouped folds and paired bootstrap, nested out-of-fold evaluation, read-only bridges to the production verifier code, TinyCut and SBDV2, and the `rescue_verifier` prototype |
| `experiments/e01…e11` | One script per question; each writes its tables to `results/` |
| `results/` | Aggregate result tables (CSV/JSON). Per-video tables containing ground-truth-derived counts stay outside the repository |
| `frozen_candidates/` | Exploratory candidates frozen before any held-out data exists (`MANIFEST.json` holds their SHA-256) |
| `heldout_tools/` | Label validation, inter-annotator agreement, sealing and sealed scoring for the new held-out set. They never run a detector |
| `tests/` | 28 tests for the research code (2 need the SHOT200 data and are skipped without it) |

## Data (never committed)

The experiments read the SHOT200 development data read-only from a folder named by `SBD_RESEARCH_DATA`:

```
$SBD_RESEARCH_DATA/drive/gt_scenes_dict_baseline_v2.pickle     ground truth (200 videos, 2,516 transitions)
$SBD_RESEARCH_DATA/drive/autoshot_probs_SHOT.npz                AutoShot per-frame probabilities
$SBD_RESEARCH_DATA/drive/omni_v15_results.json                  OmniShotCut v1.5 archive
$SBD_RESEARCH_DATA/drive/omni_preview_results.json              OmniShotCut Preview archive
$SBD_RESEARCH_DATA/frames/<video>.npy                           48x27 RGB frame caches (uint8)
```

`sbdlab/data.py` checks every file against the SHA-256 recorded in the frozen provenance manifest, and the pickle is opened
with an unpickler that only accepts numpy arrays. Videos, frames and labels must never be added to the repository.

Frame-based experiments need a native SBDV2 library built from the unmodified `third_party/sbdv2` sources in a scratch
copy (on Linux: `bash build.sh`) and `SBDV2_LIB=/path/to/libsbdv.so`. The Windows DLL in the repository is never rebuilt
or replaced.

## Reproduce

```
export SBD_RESEARCH_DATA=/path/to/data SBDV2_LIB=/path/to/libsbdv.so SBD_CACHE=/tmp/sbd_cache
python experiments/e01_cpp_verifier_oof_audit.py        # C++ verifier: in-sample vs out-of-fold
python experiments/e02_python_verifier_oof_audit.py     # Python verifiers: parity, in-sample vs out-of-fold, Omni ablations
python experiments/e03_candidate_coverage.py            # recall ceilings of every candidate source
python experiments/e04_candidates_features_fusion.py    # candidate / feature / fusion arms
python experiments/e04b_rescue_followup.py              # follow-up on the best arm
python experiments/e05_autoshot_decoders.py             # AutoShot decoders, nested CV
python experiments/e06_tinycut.py                       # TinyCut parity, decoder, C++ verifier out-of-fold
python experiments/e07_shared_footage.py                # videos that share footage
python experiments/e08_source_group_sensitivity.py      # estimates with footage-sharing videos grouped
python experiments/e09_subgroups.py                     # subgroups and hard/gradual recall
python experiments/e10_heldout_power.py                 # power of the planned held-out comparisons
python -m pytest research/sbd_improvement/tests -q      # from the repository root
```

`SBD_CACHE` (default: the system temp folder) holds derived tables with ground-truth-derived labels; keep it outside the
repository. Parity checks read the frozen per-video results from `SBD_FROZEN_PER_VIDEO` (default: the project's
`SBD_CODEX_REPORT/03_FROZEN_EXPERIMENT_RESULTS/per_video_11_modes_exploratory.csv`).

`e11_freeze_rescue_verifier.py` has already been run once; it refuses to overwrite the frozen model.

Environment used: Python 3.13, numpy 2.1.3, scikit-learn 1.6.1 (the application's pin), joblib 1.4.2, torch 2.16.0 CPU
(TinyCut's reference fixture reproduces to 2e-8 with it), g++ build of SBDV2 2.0.
