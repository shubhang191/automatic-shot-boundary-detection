"""Candidate sets and detector-evidence features for the Round 2 verifier arms.

The B3 recipe (round-1 ``sbdlab.rescue_verifier``) is reused unchanged. ``merge`` below is the same grouping rule as
``rescue_verifier.merge`` with three extra candidate kinds (PERSIST base/low runs and gradual peaks); on B3's own
candidate kinds it returns exactly what the round-1 function returns (tests/test_candidates.py checks this).
"""
import numpy as np
from sbdlab.rescue_verifier import FLAGS, PFEATS, p_feats
from . import persist_scores

PS_FEATS = ["ps_at", "ps_max_near", "ps_run_mean", "ps_ctx", "ps_contrast", "ps_density",
            "ps_g_change", "ps_g_transient", "ps_g_return", "ps_g_joint"]
EXTRA_KINDS = {"ps_base": "in_ps_base", "ps_low": "in_ps_low", "grad": "in_grad"}
# Representative priority when several sources report the same event (lower wins). Round-1 ranks: AutoShot official 0,
# OmniShotCut 1, AutoShot low 2, rescue 3. PERSIST comes after AutoShot and before rescue peaks; gradual peaks last.
RANK = {"as_base": 0, "omni": 1, "as_low": 2, "ps_base": 2.4, "ps_low": 2.6, "rescue": 3, "grad": 4}


def run_pairs(p, thr):
    """Maximal runs of frames with p > thr (the legacy verifier's rule, sbd_verifier.run_pairs)."""
    on = np.asarray(p) > thr
    if not on.any():
        return []
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def detector_runs(p, base_thr, low_thr, kind_prefix):
    """The B3 candidate rule applied to any per-frame probability curve: base runs (p > base_thr) and low runs
    (p > low_thr whose maximum stays <= base_thr), as (a, b) = (first frame of the run, first frame after it): the
    legacy verifier's bounds_of convention, the same as AutoShot's official scenes."""
    n = len(p)
    base = [(s, e + 1) for s, e in run_pairs(p, base_thr) if s > 0 and e < n - 1]
    low = [(s, e + 1) for s, e in run_pairs(p, low_thr) if s > 0 and e < n - 1 and p[s:e + 1].max() <= base_thr]
    out = [dict(a=int(a), b=int(b), kind=f"{kind_prefix}_base") for a, b in base]
    out += [dict(a=int(a), b=int(b), kind=f"{kind_prefix}_low") for a, b in low]
    for r in out:
        r["rank"] = RANK[r["kind"]]
    return sorted(out, key=lambda r: (r["a"], r["b"]))


def merge(cands):
    """Round-1 merge rule (candidates whose intervals come within 2 frames are one event; the representative is the
    highest-priority member) with flags for the extra kinds."""
    cands = sorted(cands, key=lambda r: (r["a"], r["b"]))
    groups = []
    for r in cands:
        if groups and r["a"] - 0.5 <= groups[-1]["hi"] + 2:
            groups[-1]["m"].append(r); groups[-1]["hi"] = max(groups[-1]["hi"], r["b"] + 0.5)
        else:
            groups.append(dict(m=[r], hi=r["b"] + 0.5))
    out = []
    for g in groups:
        rep = min(g["m"], key=lambda r: r["rank"]); kinds = {r["kind"] for r in g["m"]}
        om = [r for r in g["m"] if r["kind"] == "omni"]
        d = dict(a=rep["a"], b=rep["b"], in_as_base=int("as_base" in kinds), in_as_low=int("as_low" in kinds),
                 in_rescue=int("rescue" in kinds), in_omni=int(bool(om)), n_sources=len(kinds),
                 omni_hard=max([r.get("lab_hard_cut", 0) for r in om], default=0),
                 omni_sudden=max([r.get("lab_sudden_jump", 0) for r in om], default=0),
                 omni_transition=max([r.get("lab_transition", 0) for r in om], default=0),
                 omni_new=max([r.get("lab_new_start", 0) for r in om], default=0),
                 omni_n_dropped=max([r.get("n_dropped", 0) for r in om], default=0))
        d.update({flag: int(k in kinds) for k, flag in EXTRA_KINDS.items()})
        out.append(d)
    return out


def persist_feats(ps, a, b):
    """The 10 PERSIST features of candidate (a, b): B3's six score features on PERSIST's probabilities, and the four
    TRCS gates at the frame of the highest PERSIST probability in [a-2, b+2]."""
    p = ps["probs"]; n = len(p)
    aa = int(np.clip(a, 0, n - 1)); bb = int(np.clip(b, 0, n - 1))
    lo, hi = max(0, aa - 2), min(n, bb + 3)
    k = lo + int(np.argmax(p[lo:hi]))
    return p_feats(p, a, b) + [float(ps[g][k]) for g in persist_scores.GATE_KEYS]


def persist_table(ps, ab):
    return np.array([persist_feats(ps, a, b) for a, b in ab], np.float32).reshape(-1, len(PS_FEATS))


def score_table(p, ab):
    return np.array([p_feats(p, a, b) for a, b in ab], np.float32).reshape(-1, len(PFEATS))


def flags_table(mc, names):
    return np.array([[r[f] for f in names] for r in mc], np.float32).reshape(-1, len(names))


def event_assignment(ab, gt):
    """For each candidate, the ground-truth transition it is the event-aware positive for (round-1 E04.event_aware's
    rule: the candidate whose centre is nearest to each overlapping real transition), else None."""
    out = [None] * len(ab)
    if not len(ab):
        return out
    c = ab.mean(1)
    for i in range(len(gt) - 1):
        ga, gb = int(gt[i][1]), int(gt[i + 1][0])
        hit = np.where((ab[:, 0] - 0.5 <= gb + 0.5) & (ab[:, 1] + 0.5 >= ga - 0.5))[0]
        if len(hit):
            out[hit[np.argmin(np.abs(c[hit] - (ga + gb) / 2))]] = (ga, gb)
    return out
