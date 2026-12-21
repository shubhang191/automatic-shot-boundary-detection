"""Out-of-fold runs of the pre-registered verifier arms (PREREGISTRATION.md section 2), keeping per repetition the
per-video counts, the out-of-fold candidate probabilities and the thresholds, so later steps (gradual recall, segment
metrics, interval prediction) rebuild exactly the scenes that were scored.

B3-style arms use round-1 ``sbdlab.cv.oof`` unchanged. OmniShotCut arms reproduce round-1 E02's ``oof`` loop with the
probabilities kept (``omni_oof``; ``tests`` and r03 check that it returns E02's per-video counts exactly)."""
import numpy as np
from sklearn.base import clone
from sbdlab import cv, scoring
from . import common


def run_arm(tables, vids, gt, groups, reps=common.REPS, proto=None):
    proto = proto if proto is not None else common.b3_learner()
    out = dict(per=[], taus=[], probs=[], fold_of=[], kinds=[], kept=[])
    for rep in range(reps):
        fo = common.folds(groups, rep)
        per, taus, probs = cv.oof(tables, vids, gt, proto, fo, groups, 7000 + 10 * rep)
        kept, kinds = {}, {}
        for v in vids:
            t = tables[v]; tau = taus[fo[v]]
            keep = probs[v] >= tau if len(t["ab"]) else np.zeros(0, bool)
            sc = cv.scenes_from_keep(t, keep)
            assert np.array_equal(scoring.count(gt[v], sc), per[v])
            kept[v] = keep; kinds[v] = common.kind_hits(gt[v], sc)
        for k, x in (("per", per), ("taus", taus), ("probs", probs), ("fold_of", fo), ("kinds", kinds), ("kept", kept)):
            out[k].append(x)
    return out


def omni_oof(T, fam, vids, gt, proto, fold_of, groups, inner_seed, snap_w):
    """Round-1 E02.oof(T, fam, [fam], ..., omni=True, snap_w=snap_w, rescue_on=True) with the probabilities kept."""
    import e02_python_verifier_oof_audit as E2
    res, taus, probs = {}, [], {}
    for f in sorted(set(fold_of.values())):
        tr = [v for v in vids if fold_of[v] != f]; te = [v for v in vids if fold_of[v] == f]
        gl = sorted({groups[v] for v in tr}); perm = np.random.default_rng(inner_seed + f).permutation(len(gl))
        inner = {g: int(perm[i] % 3) for i, g in enumerate(gl)}; prob_in = {}
        for k in range(3):
            a = [v for v in tr if inner[groups[v]] != k]; b = [v for v in tr if inner[groups[v]] == k]
            m = clone(proto).fit(*E2.stack(T, fam, a))
            for v in b:
                prob_in[v] = m.predict_proba(T[fam][v]["X"])[:, 1] if len(T[fam][v]["ab"]) else np.zeros(0)
        to, trr = E2.choose(T, fam, tr, prob_in, gt, True, snap_w, True)
        taus.append((to, trr))
        m = clone(proto).fit(*E2.stack(T, fam, tr))
        prob = {v: (m.predict_proba(T[fam][v]["X"])[:, 1] if len(T[fam][v]["ab"]) else np.zeros(0)) for v in te}
        fn = lambda t: np.where(t["rescue"] == 1, trr, to)
        res.update(E2.counts_for(T, fam, te, prob, fn, snap_w, gt)); probs.update(prob)
    return res, taus, probs


def run_omni_arm(T, fam, vids, gt, groups, proto, snap_w, reps=common.REPS):
    import e02_python_verifier_oof_audit as E2
    out = dict(per=[], taus=[], probs=[], fold_of=[], kinds=[], kept=[])
    for rep in range(reps):
        fo = common.folds(groups, rep)
        per, taus, probs = omni_oof(T, fam, vids, gt, proto, fo, groups, 7000 + 10 * rep, snap_w)
        kept, kinds = {}, {}
        for v in vids:
            t = T[fam][v]; to, trr = taus[fo[v]]
            keep = probs[v] >= np.where(t["rescue"] == 1, trr, to) if len(t["ab"]) else np.zeros(0, bool)
            sc = E2.scenes_of(t, keep, snap_w, T["d"][v])
            assert np.array_equal(scoring.count(gt[v], sc), per[v])
            kept[v] = keep; kinds[v] = common.kind_hits(gt[v], sc)
        for k, x in (("per", per), ("taus", taus), ("probs", probs), ("fold_of", fo), ("kinds", kinds), ("kept", kept)):
            out[k].append(x)
    return out
