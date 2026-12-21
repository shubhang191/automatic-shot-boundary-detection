"""Locations used by the Round 2 experiments. Nothing here writes inside the repository except results/.

The round-1 research library (research/sbd_improvement/sbdlab) is imported READ-ONLY for the official scorer, the
grouped folds, the nested out-of-fold routine and the B3 candidate/feature code, so both rounds score identically.
"""
import os, sys, tempfile
from pathlib import Path

ROUND2 = Path(__file__).resolve().parents[1]
REPO = ROUND2.parents[1]
ROUND1 = REPO / "research" / "sbd_improvement"
RESULTS = ROUND2 / "results"

for p in (str(ROUND1), str(ROUND1 / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Derived tables and per-frame model outputs (outside the repository; some contain ground-truth-derived labels).
CACHE = Path(os.environ.get("SBD_CACHE", Path(tempfile.gettempdir()) / "sbd_cache"))
CACHE2 = CACHE / "round2"
# Per-video result tables with ground-truth-derived counts (outside the repository, like round 1).
PER_VIDEO = Path(os.environ.get("SBD_ROUND2_PER_VIDEO", CACHE2 / "per_video"))
# Local PERSIST v1.2.0 model folder: config.json + model.safetensors (+ seed1/, seed21/ for the ensemble).
PERSIST_MODEL = Path(os.environ.get("PERSIST_MODEL_DIR", "persist_model_dir_not_set"))
# TransVLM's independent re-annotation of the SHOT test videos (benchmark/labels/autoshot_test of heygen-com/TransVLM).
TRANSVLM_LABELS = Path(os.environ.get("TRANSVLM_LABELS_DIR", "transvlm_labels_dir_not_set"))

# The frozen round-1 artifact that must never change before the held-out test.
FROZEN_B3 = ROUND1 / "frozen_candidates" / "b3_rescue_verifier.joblib"
FROZEN_B3_SHA256 = "d347333f1bbc24deee62910ae0430c440951ca63ee114c2ee475e373a9daa9a3"   # frozen_candidates/MANIFEST.json


def cache_dir(*parts):
    p = CACHE2.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
