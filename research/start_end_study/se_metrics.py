"""Scores for start and end. The point-wise F1 of the project is unchanged; these numbers are reported next to it.

Main number (fixed before any result of this study was seen): mean IoU over ALL official graduals with at least 6 frames
between the two shots, where a missed transition counts 0. Intervals are [a+1, b], as in research/sbd_round2."""
import numpy as np
import pandas as pd
from se_data import MIN_GRADUAL, S, SG, bin_name


def events(gt, scenes_by_v, group=None):
    """One row per official transition of every video."""
    rows = []
    for v in gt:
        for r in SG.event_table(gt[v], scenes_by_v[v]):
            r.update(video=v, group=(group or {}).get(v, v)); rows.append(r)
    d = pd.DataFrame(rows)
    for c in ("iou", "pred_len", "start_err", "end_err"):
        if c not in d: d[c] = np.nan
    d["iou0"] = d.iou.fillna(0.0); d["long"] = (d.gt_len >= MIN_GRADUAL); d["bin"] = [bin_name(x) if x else "hard" for x in d.gt_len]
    return d


def summary(gt, scenes_by_v, group=None, ev=None):
    c = sum(S.count(gt[v], scenes_by_v[v]) for v in gt); P, R, F = S.prf(c); d = events(gt, scenes_by_v, group) if ev is None else ev
    g, h = d[d.long], d[d.kind == "hard"]; gh, hh = g[g.hit == 1], h[h.hit == 1]
    return dict(F1=F, precision=P, recall=R, graduals=len(g), gradual_recall=g.hit.mean(), IoU_all=g.iou0.mean(), IoU_found=gh.iou.mean(),
                share_IoU50=(g.iou0 >= .5).mean(), start_err_median=gh.start_err.median(), end_err_median=gh.end_err.median(),
                hard_kept_sharp=(hh.pred_len <= 1).mean())


def table(gt, methods, group=None):
    return pd.DataFrame({m: summary(gt, s, group) for m, s in methods.items()}).T


def by_length(gt, methods, col="iou0"):
    """Mean IoU (missed = 0) by length of the official transition, one column per method, with the number of events."""
    ev = {m: events(gt, s) for m, s in methods.items()}; first = next(iter(ev.values())); g = first[first.kind == "gradual"]
    order = sorted(g.bin.unique(), key=lambda b: int(b.split("-")[0].rstrip("+"))); T = {"events": g.groupby("bin").size()}
    T.update({m: d[d.kind == "gradual"].groupby("bin")[col].mean() for m, d in ev.items()})
    return pd.DataFrame(T).loc[order]


def bootstrap_diff(gt, a, b, group=None, reps=10000, seed=0):
    """Difference of the main number, method a minus method b, with a 95% interval from resampling whole videos (or source
    groups), because transitions of one video are not independent."""
    x, y = events(gt, a, group), events(gt, b, group); d = pd.DataFrame(dict(g=x.group, d=x.iou0 - y.iou0))[x.long.values]
    t = d.groupby("g").d.agg(["sum", "size"]).to_numpy(float); k = np.random.default_rng(seed).integers(0, len(t), (reps, len(t)))
    q = t[k].sum(1); r = q[:, 0] / q[:, 1]; lo, hi = np.percentile(r, [2.5, 97.5])
    per = d.groupby("g").d.mean()
    return dict(diff=float(t[:, 0].sum() / t[:, 1].sum()), low=float(lo), high=float(hi), units=len(t), units_better=int((per > 1e-9).sum()), units_worse=int((per < -1e-9).sum()))


def balanced(ev):
    """Used only to choose a threshold on SHOT200: the mean of the gradual IoU and of the IoU of hard cuts, where a hard cut
    counts as the two-frame interval [a, b], so that widening every cut is punished."""
    g, h = ev[ev.long], ev[ev.kind == "hard"]
    iou = np.where(h.hit == 1, _iou2(h), 0.0)
    return float((g.iou0.mean() + iou.mean()) / 2)


def _iou2(h):
    pa, pb = h.get("pred_a", pd.Series(np.nan, h.index)), h.get("pred_b", pd.Series(np.nan, h.index))
    inter = (np.minimum(h.b, pb) - np.maximum(h.a, pa)).clip(lower=0); union = np.maximum(h.b, pb) - np.minimum(h.a, pa)
    return (inter / union).fillna(0.0)
