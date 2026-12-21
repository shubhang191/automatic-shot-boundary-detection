"""Read-only access to the repository's legacy Python verifier code and fitted bundles, for research replays.

Nothing here changes or re-saves a production file. The bundles are hash-checked against the same digests that
src/legacy_python/integration_adapter.py enforces, and the feature code is imported from src/legacy_python unchanged,
so the candidate tables used for out-of-fold refits are the ones the application computes."""
import sys
import numpy as np
from . import paths
from .data import sha256

LEGACY = paths.REPO / "src" / "legacy_python"
BUNDLE_DIR = paths.REPO / "models" / "legacy_python"
# Copied from src/legacy_python/integration_adapter.py (BUNDLES); tests/test_legacy_bridge.py checks they still agree.
BUNDLES = {
    "autoshot": ("verifier_v15_idea12.joblib", "b057ac00be1defafc0d7df5838f82e842a482324f5f073357c78d7fe66e61d46"),
    "omni": ("omni_verifier_v15.joblib", "3e18cde1c20f8240cf178889ebf392d5d9b4281a14ca0786683020b8d03d3090"),
}


def modules():
    if str(LEGACY) not in sys.path:
        sys.path.insert(0, str(LEGACY))
    import sbd_verifier as V1, sbd_verifier3 as V3, sbd_omni_verifier as VO, sbd_refine as R
    return V1, V3, VO, R


def load_bundle(family):
    import joblib
    name, digest = BUNDLES[family]
    p = BUNDLE_DIR / name
    if sha256(p) != digest:
        raise RuntimeError(f"{name} does not match the digest the application enforces")
    return joblib.load(p)


def label(a, b, gt):
    """The repository's own training label (third_party/sbdv2/python/sbdv_train._label): 1 when candidate (a, b)
    overlaps a ground-truth transition [end_i, start_i+1] widened by half a frame on each side."""
    for i in range(len(gt) - 1):
        ga, gb = int(gt[i][1]), int(gt[i + 1][0])
        if a - 0.5 <= gb + 0.5 and b + 0.5 >= ga - 0.5:
            return 1
    return 0


def frame_diff(frames):
    """d[t] = mean |frame t - frame t-1| / 255, exactly as sbd_refine.snap computes it."""
    n = len(frames); d = np.zeros(n, np.float32)
    if n > 1:
        d[1:] = np.abs(frames[1:].astype(np.int16) - frames[:-1].astype(np.int16)).mean(axis=(1, 2, 3)) / 255.0
    return d


def snap_with_diff(scenes, d, w=8, min_ratio=1.5):
    """sbd_refine.snap with the frame differences precomputed (identical decisions; see tests/test_legacy_bridge.py)."""
    S = [list(map(int, r)) for r in scenes]; n = len(d)
    if w <= 0 or n < 2 or len(S) < 2:
        return np.array(S, dtype=int).reshape(-1, 2), 0
    moved = 0
    for i in range(1, len(S)):
        if S[i][0] - S[i - 1][1] != 1:
            continue
        b = S[i][0]
        lo, hi = max(S[i - 1][0] + 1, b - w, 1), min(S[i][1], b + w, n - 1)
        if hi < lo:
            continue
        cand = np.arange(lo, hi + 1)
        best = int(cand[np.argmax(d[cand])])
        if best != b and d[best] > min_ratio * max(float(d[b]), 1e-6):
            S[i][0] = best; S[i - 1][1] = best - 1; moved += 1
    return np.array(S, dtype=int).reshape(-1, 2), moved
