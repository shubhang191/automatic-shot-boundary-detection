"""Segment-level evaluation of shot transitions, kept separate from the SHOT200 point scorer (which is unchanged and
remains the primary metric).

Conventions: a transition (a, b) (a = last frame of the outgoing shot, b = first frame of the incoming shot) occupies the
frame interval [a+1, b] on the continuous frame axis (zero length for a hard cut, b - a - 1 frames for a gradual one)
and the time interval [(a+1)/fps, b/fps].
"""
import numpy as np
from sbdlab import scoring


def transitions(scenes):
    return scoring.bounds_of_scenes(scenes)


def match_pairs(gt_scenes, pred_scenes, tol=2):
    """The official ordered one-to-one matching (scoring.match), returning the matched (gt index, pred index) pairs."""
    g = scoring._trans(gt_scenes, tol); p = scoring._trans(pred_scenes, tol)
    pairs, i, j = [], 0, 0
    while i < len(g) and j < len(p):
        if p[j, 1] < g[i, 0]:
            j += 1
        elif p[j, 0] > g[i, 1]:
            i += 1
        else:
            pairs.append((i, j)); i += 1; j += 1
    return pairs


def interval_iou(g, p):
    """IoU of the frame intervals [a+1, b] of two transitions; two zero-length intervals count 1 only if equal."""
    g0, g1 = g[0] + 1, g[1]; p0, p1 = p[0] + 1, p[1]
    inter = max(0.0, min(g1, p1) - max(g0, p0)); union = max(g1, p1) - min(g0, p0)
    if g1 - g0 == 0 and p1 - p0 == 0:
        return 1.0 if g0 == p0 else 0.0
    return inter / union if union > 0 else 0.0


def event_table(gt_scenes, pred_scenes, tol=2):
    """One row per ground-truth transition: kind, hit, and for hits the matched prediction's IoU and boundary errors."""
    gt = transitions(gt_scenes); pr = transitions(pred_scenes)
    m = dict(match_pairs(gt_scenes, pred_scenes, tol))
    rows = []
    for i, (a, b) in enumerate(gt):
        r = dict(a=a, b=b, kind="hard" if b == a + 1 else "gradual", gt_len=b - a - 1, hit=int(i in m))
        if i in m:
            pa, pb = pr[m[i]]
            r.update(pred_a=pa, pred_b=pb, pred_len=pb - pa - 1, iou=interval_iou((a, b), (pa, pb)),
                     start_err=abs(pa - a), end_err=abs(pb - b))
        rows.append(r)
    return rows


def time_segments(scenes, fps):
    return [dict(start_time=(a + 1) / fps, end_time=b / fps) for a, b in transitions(scenes)]


def frames_from_time_segments(segs, fps, n):
    """Inverse of time_segments (rounded to frames), returning scenes for the point scorer."""
    cuts = []
    for s in segs:
        a = int(round(s["start_time"] * fps)) - 1; b = int(round(s["end_time"] * fps))
        b = max(b, a + 1)
        if 0 <= a and b <= n - 1:
            cuts.append((a, b))
    return scoring.scenes_from_cuts(cuts, n)


def transvlm(gt_scenes, pred_scenes, fps, n_frames):
    """TransVLM's segment scorer (transvlm_eval, installed unchanged from its repository) on frame-based scenes.
    gt_scenes / pred_scenes: {video: scenes}; fps, n_frames: {video: value}. Returns (per_tolerance, ttmean)."""
    from transvlm_eval.pipeline import score
    gt = {v: time_segments(gt_scenes[v], fps[v]) for v in gt_scenes}
    pr = {v: time_segments(pred_scenes[v], fps[v]) for v in gt_scenes}
    dur = {v: n_frames[v] / fps[v] for v in gt_scenes}
    return score(gt, pr, dur)


def summarise_events(rows):
    """Recall by kind and localisation of matched gradual events."""
    import pandas as pd
    df = pd.DataFrame(rows)
    out = {}
    for k in ("hard", "gradual"):
        d = df[df.kind == k]
        out[f"recall_{k}"] = float(d.hit.mean()) if len(d) else np.nan
        out[f"n_{k}"] = int(len(d))
    g = df[(df.kind == "gradual") & (df.hit == 1)]
    if len(g):
        out.update(grad_iou_mean=float(g.iou.mean()), grad_iou_ge_05=float((g.iou >= 0.5).mean()),
                   grad_start_err_median=float(g.start_err.median()), grad_end_err_median=float(g.end_err.median()),
                   grad_start_err_mean=float(g.start_err.mean()), grad_end_err_mean=float(g.end_err.mean()),
                   grad_pred_point_share=float((g.pred_len == 0).mean()))
    return out
