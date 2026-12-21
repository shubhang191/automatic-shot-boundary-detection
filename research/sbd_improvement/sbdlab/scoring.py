"""Scoring that reproduces AutoShot's official evaluate_scenes (third_party/autoshot/utils.py)
exactly, plus a matching variant that reports WHICH events were hit or missed.

Conventions (same as the official scorer and the app):
  scenes = int array [[start, end], ...], zero-based, inclusive ends.
  a boundary (a, b): a = last frame of the outgoing shot, b = first frame of the incoming shot.
  hard cut: b == a + 1; gradual: b > a + 1 (frames a+1..b-1 are the transition).
"""
import numpy as np


def _trans(scenes, tol=2):
    s = np.asarray(scenes, np.float32).reshape(-1, 2) + np.array([[-0.5 + tol / 2, 0.5 - tol / 2]], np.float32)
    return np.stack([s[:-1, 1], s[1:, 0]], 1)


def match(gt_scenes, pred_scenes, tol=2):
    """Official ordered one-to-one matching. Returns (pred_is_tp, gt_is_hit) boolean arrays."""
    return match_transitions(_trans(gt_scenes, tol), _trans(pred_scenes, tol))


def match_transitions(g, p):
    """The official matching loop on transition intervals (k, 2), already widened by the tolerance."""
    g = np.asarray(g, np.float32).reshape(-1, 2); p = np.asarray(p, np.float32).reshape(-1, 2)
    ptp = np.zeros(len(p), bool); ghit = np.zeros(len(g), bool)
    i = j = 0
    while i < len(g) and j < len(p):
        if p[j, 1] < g[i, 0]:
            j += 1
        elif p[j, 0] > g[i, 1]:
            i += 1
        else:
            ptp[j] = True; ghit[i] = True; i += 1; j += 1
    return ptp, ghit


def count(gt_scenes, pred_scenes, tol=2):
    """[TP, FP, FN] exactly as evaluate_scenes counts them."""
    ptp, ghit = match(gt_scenes, pred_scenes, tol)
    tp = int(ptp.sum())
    return np.array([tp, len(ptp) - tp, len(ghit) - tp], np.int64)


def prf(c):
    tp, fp, fn = [float(x) for x in c]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return p, r, f


def f1(c):
    return prf(c)[2]


def bounds_of_scenes(scenes):
    s = np.asarray(scenes).reshape(-1, 2)
    return [(int(s[i][1]), int(s[i + 1][0])) for i in range(len(s) - 1)]


def scenes_from_cuts(cuts, T):
    """Kept cuts (a, b) -> scenes. Cuts overlapping an earlier kept cut are skipped (same rule as
    build_scenes() in the Python verifiers and in the C++ SBDV2 code)."""
    out, start = [], 0
    for a, b in sorted((int(a), int(b)) for a, b in cuts):
        if a < start or b <= a or b > T - 1:
            continue
        out.append([start, a]); start = b
    out.append([start, T - 1])
    return np.array(out, dtype=np.int64)


def official_autoshot_scenes(probs, thr=0.296):
    """The app's AutoShot decoder (detectors/autoshot.py: official predictions_to_scenes on p > thr)."""
    predictions = (np.asarray(probs) > thr).astype(np.uint8)
    scenes = []
    t, previous, start = -1, 0, 0
    for i, t in enumerate(predictions):
        if previous == 1 and t == 0:
            start = i
        if previous == 0 and t == 1 and i != 0:
            scenes.append([start, i])
        previous = t
    if t == 0:
        scenes.append([start, i])
    if not scenes:
        scenes = [[0, len(predictions) - 1]]
    return np.array(scenes, dtype=np.int64)


def omni_to_gt_format(ranges, intra=None):
    """OmniShotCut half-open ranges -> inclusive 'General' scenes (sbd_refine.to_gt_format)."""
    keep = [k for k in range(len(ranges)) if intra is None or intra[k] == "General"]
    return np.array([[int(ranges[k][0]), int(ranges[k][1]) - 1] for k in keep], dtype=np.int64).reshape(-1, 2)


def event_kinds(gt_scenes):
    """'hard' / 'gradual' for each GT boundary."""
    return ["hard" if b == a + 1 else "gradual" for a, b in bounds_of_scenes(gt_scenes)]


def boundary_ignored(a, b, ignore):
    """A boundary (a, b) is ignored when any of its frames a..b lies inside an ignore span [s, e] (inclusive)."""
    return any(a <= e and b >= s for s, e in ignore)


def count_with_ignore(gt_scenes, pred_scenes, ignore=(), tol=2):
    """[TP, FP, FN] after removing every ground-truth and predicted boundary that touches an ignore span
    (the held-out plan's rule: no TP, FP or FN inside ambiguous spans). With no spans this equals count()."""
    ignore = [tuple(map(int, x)) for x in ignore]
    if not ignore:
        return count(gt_scenes, pred_scenes, tol)
    gt_scenes = np.asarray(gt_scenes).reshape(-1, 2); pred_scenes = np.asarray(pred_scenes).reshape(-1, 2)
    gk = [i for i, (a, b) in enumerate(bounds_of_scenes(gt_scenes)) if not boundary_ignored(a, b, ignore)]
    pk = [i for i, (a, b) in enumerate(bounds_of_scenes(pred_scenes)) if not boundary_ignored(a, b, ignore)]
    ptp, ghit = match_transitions(_trans(gt_scenes, tol)[gk], _trans(pred_scenes, tol)[pk])
    tp = int(ptp.sum())
    return np.array([tp, len(ptp) - tp, len(ghit) - tp], np.int64)
