"""B3 + gradual candidate tables on the 191 SHOT200 videos with frame caches, the X6(iii) fit, and the out-of-fold
reproduction of the published B3 (e04b, r04) and X6 (r04) numbers.

Folds, seeds, learners, threshold rule and labels are the published ones; the round-1 and round-2 modules are imported
unchanged. Needs $SBD_RESEARCH_DATA (see sbdlab/data.py) and $SBDV2_LIB.
"""
import json
import joblib
import numpy as np
import xd_env
import xd_longvideo as LV
import x6_postprocessor as X6
from r2lab import common, oofrun, segments, stats2
from r2lab.candidates import event_assignment
from r2lab.gradual import GRAD_FEATS
from sbdlab import cv, data, legacy, paths as p1, rescue_verifier as RV, scoring

# The nine SHOT200 videos without a frame cache in the published study (the Drive connector used there could not read them).
# Colab sees all 200, so they are excluded explicitly to reproduce the published 191-video numbers and the frozen fits.
EXCLUDED_9 = ("52251949405", "51910832568", "50790423077", "50777251302", "35460496768", "35087786411", "33338203782",
              "28251171415", "20915607770")
CACHE_DIGEST_191 = "3b5dee09a3c1640f7b7b6905e7624c2c2d6045dec1dfad9a2f32b336a7b90617"   # sbd_round2/results/MANIFEST.json


def engine():
    """(SBDV2 engine with the shipped generic model, the 30 local feature names)."""
    sbdv, TR = p1.import_sbdv2()
    xd_env.check_sha(p1.SHIPPED_GENERIC_MODEL, xd_env.GENERIC_SBDM_SHA256, "shipped SBDV2 model")
    return sbdv.Model(str(p1.SHIPPED_GENERIC_MODEL), lib=p1.sbdv2_lib()), list(TR.FEATS_LOCAL)


def feature_names(local_names):
    return list(local_names) + list(RV.PFEATS) + list(RV.FLAGS) + list(GRAD_FEATS)


def videos():
    return [v for v in common.video_list() if v not in EXCLUDED_9]


def frame_cache_digest(vids):
    """Same recipe as r06_hash_manifest.digest_of, over the frame caches of these videos."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(data.root() / "frames" / f"{v}.npy" for v in vids):
        h.update(f.name.encode()); h.update(xd_env.sha256(f).encode())
    return h.hexdigest()


def event_aware(ab, gt):
    """Round-1 E04.event_aware (one positive candidate per real transition)."""
    return np.array([int(g is not None) for g in event_assignment(ab, gt)], int)


def one_table(probs, frames, gt, eng, names):
    ab, X46 = LV.b3_features(probs, frames, eng, names)
    Xg = LV.gradual_features(frames, ab) if len(ab) else np.zeros((0, len(GRAD_FEATS)), np.float32)
    return dict(n=len(frames), ab=ab, X=X46, X59=np.concatenate([X46, Xg], 1), y=event_aware(ab, gt))


def build(vids, log=print):
    """{video: table}, one cached file per video so an interrupted run resumes."""
    out = {}; gt = data.load_gt(); P = data.load_autoshot_probs(); eng, names = engine()
    d = xd_env.scratch() / "shot200_tables"; d.mkdir(exist_ok=True)
    for i, v in enumerate(vids):
        f = d / f"{v}.joblib"
        if not f.is_file():
            joblib.dump(one_table(P[v], data.load_frames(v, mmap=False), gt[v], eng, names), f.with_suffix(".part"))
            f.with_suffix(".part").replace(f)
        out[v] = joblib.load(f)
        if log and i % 20 == 0: log(f"tables {i + 1}/{len(vids)}")
    return out


def fit_x6(tables, vids, gt):
    """The two X6(iii) regressors, fitted on the event-aware matched transitions of ``vids`` in this order."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    X, ys, ye = [], [], []
    for v in vids:
        t = tables[v]
        if not len(t["ab"]):
            continue
        for i, g in enumerate(event_assignment(t["ab"], gt[v])):
            if g is not None:
                X.append(t["X59"][i]); ys.append(g[0] - t["ab"][i, 0]); ye.append(g[1] - t["ab"][i, 1])
    X = np.array(X)
    ms = HistGradientBoostingRegressor(loss="absolute_error", random_state=0).fit(X, ys)
    me = HistGradientBoostingRegressor(loss="absolute_error", random_state=0).fit(X, ye)
    return ms, me, len(X)


def b3_e04b(tables, vids, gt, reps=10):
    """e04b's B3 row: exact duplicates grouped, 10 fold seeds; mean micro F1 over repetitions."""
    groups = data.video_groups(vids); proto = common.b3_learner(); f = []
    for r in range(reps):
        from sbdlab import stats
        per, _, _ = cv.oof(tables, vids, gt, proto, stats.group_folds(groups, 5, seed=1000 + r), groups, 7000 + 10 * r)
        f.append(scoring.f1(sum(per.values())))
    return dict(F1_mean=float(np.mean(f)), F1_min=float(min(f)), F1_max=float(max(f)))


def b3_x6_r04(tables, vids, gt, reps=10):
    """r04's B3 (native spans) and X6(iii) rows with source groups: pooled counts and localisation of gradual events."""
    groups = common.source_groups(vids); run = oofrun.run_arm(tables, vids, gt, groups, reps=reps)
    native, learned = [], []
    for r in range(reps):
        fo = run["fold_of"][r]; nat, lrn = {}, {}
        for f in range(5):
            ms, me, _ = fit_x6(tables, [v for v in vids if fo[v] != f], gt)
            for v in (v for v in vids if fo[v] == f):
                t = tables[v]; keep = run["kept"][r][v]
                nat[v] = cv.scenes_from_keep(t, keep)
                lrn[v] = X6.apply(dict(start_model=ms, end_model=me), t["ab"], keep, t["X59"], t["n"])["scenes"] if len(t["ab"]) else nat[v]
        native.append(nat); learned.append(lrn)
    out = {}
    for name, preds in (("B3_native", native), ("B3_X6", learned)):
        m = stats2.micro(stats2.pool([{v: scoring.count(gt[v], p[v]) for v in vids} for p in preds]))
        rows = [r for p in preds for v in vids for r in segments.event_table(gt[v], p[v])]
        m.update(segments.summarise_events(rows)); out[name] = m
    return out


def published():
    """The published numbers, read from the committed result files."""
    import csv
    e = next(r for r in csv.DictReader(open(xd_env.ROUND1 / "results/e04b_rescue_followup_summary.csv")) if r["arm"].startswith("B3 "))
    m = json.load(open(xd_env.ROUND2 / "results/r04_segments_intervals.json"))["methods"]
    keys = ("TP", "FP", "FN", "grad_iou_mean", "grad_iou_ge_05", "grad_start_err_mean", "grad_end_err_mean", "grad_pred_point_share")
    pick = lambda n: {k: m[n]["all_191"]["shot"][k] for k in keys}
    return dict(e04b={k: float(e[k]) for k in ("F1_mean", "F1_min", "F1_max")}, B3_native=pick("R0b (out-of-fold)"),
                B3_X6=pick("X6(iii) B3 decisions, learned spans"))


def compare(got, want, tol=1e-5):
    """Rows (quantity, published, reproduced, ok). Counts must be equal, rates within 1e-5 (the stored rounding is 1e-6)."""
    rows = []
    for block, w in want.items():
        for k, x in w.items():
            y = got[block][k]
            rows.append(dict(block=block, quantity=k, published=x, reproduced=y,
                             ok=bool(x == y if isinstance(x, int) else abs(x - y) <= tol)))
    return rows
