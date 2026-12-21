"""Paired statistics for Round 2 (PREREGISTRATION.md section 9). The unit of resampling and of randomisation is a
source group of videos (exact duplicates and footage-sharing videos together), never an event or a candidate."""
import numpy as np
from scipy.stats import wilcoxon
from sbdlab import scoring, stats

BOOT_SEED, PERM_SEED = 20261221, 20261222


def pool(per_by_rep):
    """[{video: counts}, ...] over repetitions -> {video: summed counts} (micro F1 of the pool = F1 over all reps)."""
    vids = sorted(per_by_rep[0])
    return {v: np.sum([np.asarray(p[v]) for p in per_by_rep], 0) for v in vids}


def micro(per):
    c = np.sum([np.asarray(x) for x in per.values()], 0)
    P, R, F = scoring.prf(c)
    return dict(TP=int(c[0]), FP=int(c[1]), FN=int(c[2]), P=P, R=R, F1=F)


def _group_counts(per, groups):
    gids = sorted({groups[v] for v in per}); gi = {g: i for i, g in enumerate(gids)}
    M = np.zeros((len(gids), np.asarray(next(iter(per.values()))).shape[0]))
    for v, c in per.items():
        M[gi[groups[v]]] += np.asarray(c)
    return M


def _f1_rows(S):
    return 2 * S[..., 0] / np.maximum(2 * S[..., 0] + S[..., 1] + S[..., 2], 1)


def bootstrap(per_a, per_b, groups, n=5000):
    return stats.paired_bootstrap(per_a, per_b, groups, n=n, seed=BOOT_SEED)


def sign_flip(per_a, per_b, groups, n=10000, seed=PERM_SEED):
    """Two-sided paired randomisation test of micro-F1(A) - micro-F1(B): within each source group the two methods'
    counts are swapped with probability 1/2."""
    A = _group_counts(per_a, groups); B = _group_counts(per_b, groups)
    obs = scoring.f1(A.sum(0)) - scoring.f1(B.sum(0))
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 2, size=(n, len(A)))[..., None].astype(float)
    SA = (s * A + (1 - s) * B).sum(1); SB = ((1 - s) * A + s * B).sum(1)
    d = _f1_rows(SA) - _f1_rows(SB)
    return dict(delta_f1=float(obs), p=float((1 + np.sum(np.abs(d) >= abs(obs) - 1e-12)) / (n + 1)), permutations=n, seed=seed)


def recall_sign_flip(hits_a, hits_b, n_events, groups, n=10000, seed=PERM_SEED):
    """Same test for a recall difference: hits_* and n_events are {video: count} (e.g. gradual events only)."""
    vids = sorted(n_events)
    gids = sorted({groups[v] for v in vids}); gi = {g: i for i, g in enumerate(gids)}
    A = np.zeros(len(gids)); B = np.zeros(len(gids)); N = np.zeros(len(gids))
    for v in vids:
        A[gi[groups[v]]] += hits_a[v]; B[gi[groups[v]]] += hits_b[v]; N[gi[groups[v]]] += n_events[v]
    obs = (A.sum() - B.sum()) / N.sum()
    rng = np.random.default_rng(seed); s = rng.integers(0, 2, size=(n, len(A))).astype(float)
    d = ((s * A + (1 - s) * B).sum(1) - ((1 - s) * A + s * B).sum(1)) / N.sum()
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(A), size=(5000, len(A)))
    bd = (A[idx].sum(1) - B[idx].sum(1)) / np.maximum(N[idx].sum(1), 1)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    return dict(delta_recall=float(obs), ci_low=float(lo), ci_high=float(hi),
                p=float((1 + np.sum(np.abs(d) >= abs(obs) - 1e-12)) / (n + 1)))


def holm(pvals):
    """{name: p} -> {name: Holm-adjusted p}."""
    names = sorted(pvals, key=lambda k: pvals[k]); m = len(names); out = {}; running = 0.0
    for i, k in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvals[k])); out[k] = running
    return out


def per_video(per_a, per_b, groups):
    """Per-video F1 differences (videos with at least one transition), wins/ties/losses, and a Wilcoxon signed-rank
    test on source-group-level F1 differences."""
    vids = [v for v in sorted(per_a) if per_a[v][0] + per_a[v][2] > 0]
    fa = np.array([scoring.f1(per_a[v]) for v in vids]); fb = np.array([scoring.f1(per_b[v]) for v in vids])
    d = fa - fb
    A = _group_counts({v: per_a[v] for v in vids}, groups); B = _group_counts({v: per_b[v] for v in vids}, groups)
    gd = _f1_rows(A) - _f1_rows(B)
    nz = gd[np.abs(gd) > 1e-12]
    w = wilcoxon(nz) if len(nz) > 0 else None
    return dict(videos=len(vids), wins=int((d > 1e-12).sum()), ties=int((np.abs(d) <= 1e-12).sum()),
                losses=int((d < -1e-12).sum()), mean_video_delta=float(d.mean()), median_video_delta=float(np.median(d)),
                groups=len(gd), group_wins=int((gd > 1e-12).sum()), group_losses=int((gd < -1e-12).sum()),
                wilcoxon_p=float(w.pvalue) if w is not None else 1.0)


def candidate_level(y, pa, pb, cgroups, n=5000):
    """Out-of-fold log-loss and ROC AUC of two probability vectors on the SAME candidates, with group-bootstrap 95% CIs
    of the differences (A - B; negative log-loss difference = A better)."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); pa = np.clip(np.asarray(pa, float), 1e-6, 1 - 1e-6); pb = np.clip(np.asarray(pb, float), 1e-6, 1 - 1e-6)
    la = -(y * np.log(pa) + (1 - y) * np.log(1 - pa)); lb = -(y * np.log(pb) + (1 - y) * np.log(1 - pb))
    gids, inv = np.unique(np.asarray(cgroups), return_inverse=True)
    rng = np.random.default_rng(BOOT_SEED); dl, da = [], []
    members = [np.flatnonzero(inv == g) for g in range(len(gids))]
    for _ in range(n):
        ix = np.concatenate([members[g] for g in rng.integers(0, len(gids), len(gids))])
        dl.append(la[ix].mean() - lb[ix].mean())
        if 0 < y[ix].sum() < len(ix):
            da.append(roc_auc_score(y[ix], pa[ix]) - roc_auc_score(y[ix], pb[ix]))
    return dict(logloss_a=float(la.mean()), logloss_b=float(lb.mean()), d_logloss=float(la.mean() - lb.mean()),
                d_logloss_lo=float(np.percentile(dl, 2.5)), d_logloss_hi=float(np.percentile(dl, 97.5)),
                auc_a=float(roc_auc_score(y, pa)), auc_b=float(roc_auc_score(y, pb)),
                d_auc=float(roc_auc_score(y, pa) - roc_auc_score(y, pb)),
                d_auc_lo=float(np.percentile(da, 2.5)), d_auc_hi=float(np.percentile(da, 97.5)), candidates=int(len(y)))
