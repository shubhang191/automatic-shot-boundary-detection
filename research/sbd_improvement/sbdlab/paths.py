"""Locations of read-only repository code used by the experiments."""
import os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SBDV2 = REPO / "third_party" / "sbdv2"
SHIPPED_GENERIC_MODEL = SBDV2 / "models" / "generic_local.sbdm"


def sbdv2_lib():
    """A Linux build of the unmodified SBDV2 sources (bash third_party/sbdv2/build.sh in a scratch copy).
    Set SBDV2_LIB to its libsbdv.so. The Windows DLL in the repository is never rebuilt or replaced."""
    p = os.environ.get("SBDV2_LIB")
    if not p or not Path(p).is_file():
        raise RuntimeError("Set SBDV2_LIB to a libsbdv.so built from third_party/sbdv2 (see research README)")
    return p


def import_sbdv2():
    sys.path.insert(0, str(SBDV2 / "python"))
    import sbdv, sbdv_train
    return sbdv, sbdv_train


import tempfile
# Scratch space for derived tables (they contain ground-truth-derived labels, so they stay outside the repository).
CACHE = Path(os.environ.get("SBD_CACHE", Path(tempfile.gettempdir()) / "sbd_cache"))
# The frozen per-video results of the 11-mode benchmark (SBD_CODEX_REPORT/03_FROZEN_EXPERIMENT_RESULTS), used for parity checks.
FROZEN_PER_VIDEO = Path(os.environ.get("SBD_FROZEN_PER_VIDEO",
                                       "/mnt/project-files/SBD_CODEX_REPORT/03_FROZEN_EXPERIMENT_RESULTS/per_video_11_modes_exploratory.csv"))
