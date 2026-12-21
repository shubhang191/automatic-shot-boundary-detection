"""Grouped splitting and paired bootstrap helpers. The unit of resampling is a GROUP of videos
(a video plus any exact/near duplicates), never an individual event."""
import numpy as np
from .scoring import f1


def group_folds(groups, k, seed):
    """groups: {video: group_id}. Returns {video: fold} with whole groups assigned to folds."""
    gids = sorted(set(groups.values()))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(gids))
    fold_of_group = {g: int(perm[i] % k) for i, g in enumerate(gids)}
    return {v: fold_of_group[g] for v, g in groups.items()}


def paired_bootstrap(per_a, per_b, groups=None, n=5000, seed=20261221):
    """F1(A) - F1(B) with a percentile 95% interval, resampling groups of videos with replacement.
    per_a, per_b: {video: [TP, FP, FN]} over the SAME videos."""
    vids = sorted(per_a)
    assert set(vids) == set(per_b), "paired comparison needs the same videos"
    groups = groups or {v: v for v in vids}
    gids = sorted(set(groups[v] for v in vids))
    gi = {g: i for i, g in enumerate(gids)}
    A = np.zeros((len(gids), 3)); B = np.zeros((len(gids), 3))
    for v in vids:
        A[gi[groups[v]]] += per_a[v]; B[gi[groups[v]]] += per_b[v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gids), size=(n, len(gids)))
    def F(M):
        s = M[idx].sum(1)
        return 2 * s[:, 0] / np.maximum(2 * s[:, 0] + s[:, 1] + s[:, 2], 1)
    d = F(A) - F(B)
    lo, hi = np.percentile(d, [2.5, 97.5])
    point = f1(A.sum(0)) - f1(B.sum(0))
    verdict = "A better" if lo > 0 else ("A worse" if hi < 0 else "inconclusive (CI includes 0)")
    return dict(delta_f1=float(point), ci_low=float(lo), ci_high=float(hi), verdict=verdict,
                n_groups=len(gids), n_videos=len(vids), resamples=n, seed=seed)


def bootstrap_ci(per, groups=None, n=5000, seed=20261221):
    vids = sorted(per); groups = groups or {v: v for v in vids}
    gids = sorted(set(groups[v] for v in vids)); gi = {g: i for i, g in enumerate(gids)}
    A = np.zeros((len(gids), 3))
    for v in vids: A[gi[groups[v]]] += per[v]
    idx = np.random.default_rng(seed).integers(0, len(gids), size=(n, len(gids)))
    s = A[idx].sum(1); F = 2 * s[:, 0] / np.maximum(2 * s[:, 0] + s[:, 1] + s[:, 2], 1)
    lo, hi = np.percentile(F, [2.5, 97.5])
    return float(f1(A.sum(0))), float(lo), float(hi)
