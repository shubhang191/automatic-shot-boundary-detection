"""X6(iii): learned start/end spans for transitions that a verifier has ALREADY decided to keep.

Standalone (numpy, and joblib only to load the file). It never sees or changes a keep/drop decision: it receives the
verifier's candidates (a, b) (a = last frame of the outgoing shot, b = first frame of the incoming shot), the keep mask,
and the 59 candidate features [30 SBDV2, 6 AutoShot score, 10 source flags, 13 gradual], and returns new (a, b) pairs:

    a2 = clip(a + round(start_model(X)), 0, n - 2)
    b2 = clip(b + round(end_model(X)), a2 + 1, n - 1)

This is exactly the X6(iii) step of research/sbd_round2/experiments/r04_segments_intervals.py.
"""
import hashlib, json
from pathlib import Path
import numpy as np

N_FEATURES = 59
FORMAT = "x6-span-postprocessor/1"


def predict_spans(start_model, end_model, ab, X, n):
    """New integer (a2, b2) for every candidate, aligned with ab."""
    ab = np.asarray(ab, int).reshape(-1, 2)
    if not len(ab):
        return ab.copy()
    X = np.asarray(X)
    if X.shape != (len(ab), N_FEATURES):
        raise ValueError(f"expected features of shape ({len(ab)}, {N_FEATURES}), got {X.shape}")
    if n < 2:
        raise ValueError("a video with a transition has at least two frames")
    a2 = np.clip(ab[:, 0] + np.round(start_model.predict(X)).astype(int), 0, n - 2)
    b2 = np.clip(np.maximum(ab[:, 1] + np.round(end_model.predict(X)).astype(int), a2 + 1), 1, n - 1)
    return np.stack([a2, b2], 1)


def scenes_from_cuts(cuts, n):
    """Same rule as the official scene builder of the study (sbdlab.scoring.scenes_from_cuts): cuts in time order, a cut
    that overlaps an earlier kept cut is skipped. Returns (scenes, number of skipped cuts)."""
    out, start, skipped = [], 0, 0
    for a, b in sorted((int(a), int(b)) for a, b in cuts):
        if a < start or b <= a or b > n - 1:
            skipped += 1; continue
        out.append([start, a]); start = b
    out.append([start, n - 1])
    return np.array(out, np.int64), skipped


def apply(frozen, ab, keep, X, n):
    """Learned spans for the kept candidates. ``keep`` is returned unchanged. ``skipped_overlaps`` counts kept
    transitions that the scene builder cannot emit because two learned spans overlap (and, for reference, the same count
    with the native spans): the decision is unchanged, but the emitted list can be shorter."""
    ab = np.asarray(ab, int).reshape(-1, 2); keep = np.asarray(keep, bool)
    if len(keep) != len(ab):
        raise ValueError("keep must have one entry per candidate")
    spans = predict_spans(frozen["start_model"], frozen["end_model"], ab, X, n)
    scenes, skipped = scenes_from_cuts(spans[keep], n)
    _, native_skipped = scenes_from_cuts(ab[keep], n)
    return dict(keep=keep.copy(), spans=spans, scenes=scenes, skipped_overlaps=skipped, native_skipped_overlaps=native_skipped)


def load(path, manifest=None):
    """Checks the file against its MANIFEST.json (required) before the pickle is opened."""
    path = Path(path); manifest = Path(manifest) if manifest else path.with_name("MANIFEST.json")
    m = json.loads(manifest.read_text())
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != m["sha256"]:
        raise RuntimeError(f"{path.name}: SHA-256 {got} differs from its manifest {m['sha256']}")
    import joblib, sklearn
    if sklearn.__version__ != m["sklearn"]:
        raise RuntimeError(f"the frozen X6 needs scikit-learn {m['sklearn']}, found {sklearn.__version__}")
    frozen = joblib.load(path)
    if frozen["format"] != FORMAT or len(frozen["features"]) != N_FEATURES:
        raise RuntimeError("not an X6 span post-processor file")
    return frozen, m
