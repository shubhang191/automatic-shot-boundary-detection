"""Out-of-fold evaluation of a candidate verifier with grouped, nested cross-validation.

A "table" is one video's candidates: dict(n=frame count, ab=(N, 2) int candidate cuts, X=(N, F) features, y=(N,) labels).
For every outer fold the model is fitted on the training videos only; the keep threshold is chosen by an inner grouped
3-fold cross-validation on the training videos only (micro F1 after building scenes, the same rule as evaluation); the
test videos are then decided once. Videos with no candidates are still scored (one shot, every real cut missed)."""
import numpy as np
from sklearn.base import clone
from . import scoring

TAU = np.round(np.arange(0.2, 0.81, 0.05), 2)


def scenes_from_keep(t, keep):
    ab = t["ab"][keep] if len(t["ab"]) else np.zeros((0, 2), int)
    return scoring.scenes_from_cuts([tuple(x) for x in ab], t["n"])


def per_video_counts(tables, vids, gt, prob, tau):
    out = {}
    for v in vids:
        t = tables[v]
        keep = prob[v] >= tau if len(t["ab"]) else np.zeros(0, bool)
        out[v] = scoring.count(gt[v], scenes_from_keep(t, keep))
    return out


def _stack(tables, vids, cols=None):
    sel = [v for v in vids if len(tables[v]["ab"])]
    X = np.concatenate([tables[v]["X"] for v in sel]); y = np.concatenate([tables[v]["y"] for v in sel])
    return (X if cols is None else X[:, cols]), y


def _predict(m, tables, vids, cols=None):
    out = {}
    for v in vids:
        X = tables[v]["X"]
        out[v] = m.predict_proba(X if cols is None else X[:, cols])[:, 1] if len(tables[v]["ab"]) else np.zeros(0)
    return out


def choose_tau(tables, vids, gt, prob, grid=TAU):
    best, tau = -1.0, float(grid[0])
    for t in grid:
        s = scoring.f1(sum(per_video_counts(tables, vids, gt, prob, t).values()))
        if s > best: best, tau = s, float(t)
    return tau


def oof(tables, vids, gt, proto, fold_of, groups, inner_seed, cols=None, fixed_tau=None, grid=TAU):
    """Returns ({video: [TP, FP, FN]} for every video, [tau per outer fold], {video: out-of-fold probabilities})."""
    per, taus, probs = {}, [], {}
    for f in sorted(set(fold_of[v] for v in vids)):
        tr = [v for v in vids if fold_of[v] != f]; te = [v for v in vids if fold_of[v] == f]
        if fixed_tau is None:
            gl = sorted({groups[v] for v in tr}); perm = np.random.default_rng(inner_seed + f).permutation(len(gl))
            inner = {g: int(perm[i] % 3) for i, g in enumerate(gl)}; p_in = {}
            for k in range(3):
                a = [v for v in tr if inner[groups[v]] != k]; b = [v for v in tr if inner[groups[v]] == k]
                p_in.update(_predict(clone(proto).fit(*_stack(tables, a, cols)), tables, b, cols))
            tau = choose_tau(tables, tr, gt, p_in, grid)
        else:
            tau = float(fixed_tau)
        taus.append(tau)
        p_te = _predict(clone(proto).fit(*_stack(tables, tr, cols)), tables, te, cols)
        probs.update(p_te); per.update(per_video_counts(tables, te, gt, p_te, tau))
    return per, taus, probs
