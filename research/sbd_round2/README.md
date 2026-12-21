# Research Round 2: PERSIST, gradual transitions and optical flow

A separate research workspace. It does not change the application, its models, checksums, tests or dependency pins.
The round-1 workspace (`research/sbd_improvement/`) is imported read-only for the official scorer, the grouped folds,
the nested out-of-fold routine and the B3 recipe, so both rounds score identically. The frozen B3 artifact is never
retrained or re-saved; every experiment checks its SHA-256 before and after it runs.

* `PREREGISTRATION.md`: the study plan, fixed and pushed before any Round 2 result existed.
* `REPORT.md`: the second research report (deliverables 1–8).
* `results/`: aggregate results (JSON) and `MANIFEST.json` (hashes of every input, model, artifact, code file and
  result). Per-video tables and model outputs stay outside the repository.

## Layout

| Path | What it is |
|---|---|
| `r2lab/paths.py` | Locations (all data and caches outside the repository) and the frozen-B3 hash |
| `r2lab/persist_scores.py` | PERSIST v1.2.0 on the 48x27 frame caches (crop and full input variants), paper protocol decoder |
| `r2lab/candidates.py` | Candidate sets (B3, PERSIST runs, gradual peaks), merge rule, PERSIST features, event assignment |
| `r2lab/flow.py` | Farnebäck flow on 48x27 grey frames and the 10 flow features |
| `r2lab/gradual.py` | Long-window histogram, fade and dissolve signals, the 13 gradual features, gradual candidates |
| `r2lab/segments.py` | Segment-level evaluation (interval IoU, boundary errors, TransVLM's scorer), kept apart from the point scorer |
| `r2lab/stats2.py` | Paired statistics: source-group bootstrap, sign-flip test, Holm, per-video tests, candidate-level tests |
| `r2lab/tables.py` | Candidate tables of every arm, built once and cached outside the repository |
| `r2lab/common.py`, `r2lab/oofrun.py` | Shared experiment helpers and the out-of-fold runner |
| `experiments/r01_persist_inference.py` | PERSIST per-frame outputs for every video (crop and full variants) |
| `experiments/r02_persist_detector.py` | X1: PERSIST as an independent detector |
| `experiments/r03_verifier_arms.py` | All out-of-fold verifier arms (X2, X3, X5), primary tests and decision rule |
| `experiments/r04_segments_intervals.py` | X4 segment-level evaluation and label agreement, X6 start/end intervals |
| `experiments/r05_runtime.py` | X7 runtime and memory, each component alone |
| `experiments/r06_hash_manifest.py` | `results/MANIFEST.json` |
| `tests/` | Unit tests (synthetic data, no SHOT200 needed) |

## Running

Needs the SHOT200 research data, the PERSIST v1.2.0 weights, TransVLM's `autoshot_test` labels and a Linux build of
SBDV2 (round-1 README). `persist_sbd` (v1.2.0) and `transvlm_eval` (TransVLM `evaluation/`) are installed from their
repositories with `pip install --no-deps`; PyTorch CPU from PyPI.

```bash
export SBD_RESEARCH_DATA=... SBDV2_LIB=.../libsbdv.so SBD_CACHE=...      # as in round 1
export PERSIST_MODEL_DIR=... TRANSVLM_LABELS_DIR=.../benchmark/labels/autoshot_test
python -m pytest research/sbd_round2/tests -q -p no:cacheprovider
cd research/sbd_round2
python experiments/r01_persist_inference.py --variant crop     # optionally in shards: --threads 1 --shard K/4
python experiments/r01_persist_inference.py --variant full
python experiments/r02_persist_detector.py
python experiments/r03_verifier_arms.py
python experiments/r04_segments_intervals.py
python experiments/r05_runtime.py        # alone on the machine
python experiments/r06_hash_manifest.py
```

The held-out 100-video collection is not used anywhere in this workspace.
