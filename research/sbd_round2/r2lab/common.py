"""Shared pieces of the Round 2 experiment scripts: the video list, source groups, folds, the B3 learner, the frozen-B3
hash check, per-kind hit counts, the paired comparison bundle of PREREGISTRATION.md section 9, and output helpers."""
import hashlib, json
import numpy as np
from sklearn.base import clone
from sbdlab import data, legacy, stats
from . import paths, segments, stats2

REPS = 10


def video_list():
    return [v for v in sorted(data.load_gt()) if data.has_frames(v)]


def source_groups(vids):
    """The exact duplicate pair plus the 13 footage-sharing groups of round-1 E07 (PREREGISTRATION.md section 2)."""
    extra = json.load(open(paths.ROUND1 / "results" / "e07_shared_footage_groups.json"))["candidate_groups"]
    return data.video_groups(vids, extra_groups=extra)


def folds(groups, rep):
    return stats.group_folds(groups, 5, seed=1000 + rep)


def b3_learner():
    """A fresh clone of the shipped AutoShot Python verifier's HistGradientBoostingClassifier (the round-1 B3 learner)."""
    return clone(legacy.load_bundle("autoshot")["parts"][0]["model"])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_frozen():
    """The frozen B3 artifact must be byte-identical before and after every experiment."""
    h = sha256(paths.FROZEN_B3)
    assert h == paths.FROZEN_B3_SHA256, f"frozen B3 artifact changed: {h}"
    return h


def kind_hits(gt_scenes, pred_scenes):
    """{hard_hits, hard_n, grad_hits, grad_n} with the official matching (tolerance 2)."""
    rows = segments.event_table(gt_scenes, pred_scenes)
    out = dict(hard_hits=0, hard_n=0, grad_hits=0, grad_n=0)
    for r in rows:
        k = "hard" if r["kind"] == "hard" else "grad"
        out[f"{k}_n"] += 1; out[f"{k}_hits"] += r["hit"]
    return out


def micro_row(per):
    m = stats2.micro(per)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}


def compare(per_by_rep_a, per_by_rep_b, groups, kinds_a=None, kinds_b=None):
    """The section-9 bundle for arm A against reference B, both lists of {video: [TP, FP, FN]} over the same reps.
    kinds_*: optional lists (per rep) of {video: kind_hits(...)} for the gradual-recall comparison."""
    A = stats2.pool(per_by_rep_a); B = stats2.pool(per_by_rep_b)
    ma, mb = stats2.micro(A), stats2.micro(B)
    boot = stats2.bootstrap(A, B, groups); sf = stats2.sign_flip(A, B, groups); pv = stats2.per_video(A, B, groups)
    reps = []
    for pa, pb in zip(per_by_rep_a, per_by_rep_b):
        b = stats.paired_bootstrap(pa, pb, groups)
        reps.append(dict(delta=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
    out = dict(F1_a=ma["F1"], F1_b=mb["F1"], P_a=ma["P"], P_b=mb["P"], R_a=ma["R"], R_b=mb["R"],
               delta_f1=boot["delta_f1"], ci_low=boot["ci_low"], ci_high=boot["ci_high"], p_sign_flip=sf["p"],
               reps_positive=int(sum(r["delta"] > 0 for r in reps)), reps_ci_above0=int(sum(r["ci_low"] > 0 for r in reps)),
               reps_ci_below0=int(sum(r["ci_high"] < 0 for r in reps)),
               delta_by_rep=[round(r["delta"], 5) for r in reps],
               fp_rejection=(mb["FP"] - ma["FP"]) / mb["FP"] if mb["FP"] else np.nan,
               recall_change=ma["R"] - mb["R"], precision_change=ma["P"] - mb["P"],
               TP_a=ma["TP"], FP_a=ma["FP"], FN_a=ma["FN"], TP_b=mb["TP"], FP_b=mb["FP"], FN_b=mb["FN"],
               per_video=pv)
    if kinds_a is not None and kinds_b is not None:
        vids = sorted(kinds_a[0])
        ha = {v: sum(k[v]["grad_hits"] for k in kinds_a) for v in vids}
        hb = {v: sum(k[v]["grad_hits"] for k in kinds_b) for v in vids}
        nn = {v: sum(k[v]["grad_n"] for k in kinds_a) for v in vids}
        g = stats2.recall_sign_flip(ha, hb, nn, groups)
        rd = []
        for ka, kb in zip(kinds_a, kinds_b):
            n = sum(ka[v]["grad_n"] for v in vids)
            rd.append((sum(ka[v]["grad_hits"] for v in vids) - sum(kb[v]["grad_hits"] for v in vids)) / max(n, 1))
        hh_a = sum(k[v]["hard_hits"] for k in kinds_a for v in vids); hh_b = sum(k[v]["hard_hits"] for k in kinds_b for v in vids)
        hn = sum(k[v]["hard_n"] for k in kinds_a for v in vids)
        out.update(grad_recall_a=sum(ha.values()) / sum(nn.values()), grad_recall_b=sum(hb.values()) / sum(nn.values()),
                   d_grad_recall=g["delta_recall"], d_grad_recall_lo=g["ci_low"], d_grad_recall_hi=g["ci_high"],
                   p_grad_recall=g["p"], grad_reps_positive=int(sum(d > 0 for d in rd)),
                   d_grad_recall_by_rep=[round(d, 5) for d in rd],
                   hard_recall_a=hh_a / hn, hard_recall_b=hh_b / hn)
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o


def write_json(name, obj):
    paths.RESULTS.mkdir(exist_ok=True)
    p = paths.RESULTS / name
    json.dump(jsonable(obj), open(p, "w"), indent=1)
    return p


def per_video_dir():
    paths.PER_VIDEO.mkdir(parents=True, exist_ok=True)
    return paths.PER_VIDEO
