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


def x6_training_rows(tables, vids, gt):
    """(X, start offsets, end offsets) of the event-aware matched transitions of ``vids`` in this order."""
    X, ys, ye = [], [], []
    for v in vids:
        t = tables[v]
        if not len(t["ab"]):
            continue
        for i, g in enumerate(event_assignment(t["ab"], gt[v])):
            if g is not None:
                X.append(t["X59"][i]); ys.append(g[0] - t["ab"][i, 0]); ye.append(g[1] - t["ab"][i, 1])
    return np.array(X), np.array(ys), np.array(ye)


def fit_x6_rows(X, ys, ye):
    from sklearn.ensemble import HistGradientBoostingRegressor
    ms = HistGradientBoostingRegressor(loss="absolute_error", random_state=0).fit(X, ys)
    me = HistGradientBoostingRegressor(loss="absolute_error", random_state=0).fit(X, ye)
    return ms, me


def fit_x6(tables, vids, gt):
    """The two X6(iii) regressors and the number of transitions they were fitted on."""
    X, ys, ye = x6_training_rows(tables, vids, gt)
    return *fit_x6_rows(X, ys, ye), len(X)


def b3_e04b(tables, vids, gt, reps=10):
    """e04b's B3 row: exact duplicates grouped, 10 fold seeds; mean micro F1 over repetitions."""
    groups = data.video_groups(vids); proto = common.b3_learner(); f = []
    for r in range(reps):
        from sbdlab import stats
        per, _, _ = cv.oof(tables, vids, gt, proto, stats.group_folds(groups, 5, seed=1000 + r), groups, 7000 + 10 * r)
        f.append(scoring.f1(sum(per.values())))
    return dict(F1_mean=float(np.mean(f)), F1_min=float(min(f)), F1_max=float(max(f)))


def pooled_rows(preds, vids, gt):
    """Pooled counts and localisation of gradual events over repetitions (r04's rows)."""
    m = stats2.micro(stats2.pool([{v: scoring.count(gt[v], p[v]) for v in vids} for p in preds]))
    m.update(segments.summarise_events([r for p in preds for v in vids for r in segments.event_table(gt[v], p[v])]))
    return m


def x6_r04(tables, vids, gt, run):
    """r04's X6(iii) row on the out-of-fold B3 decisions of ``run``: they stay fixed, only the span models are fitted."""
    learned = []
    for fo, kept in zip(run["fold_of"], run["kept"]):
        lrn = {}
        for f in range(5):
            ms, me, _ = fit_x6(tables, [v for v in vids if fo[v] != f], gt)
            for v in (v for v in vids if fo[v] == f):
                t = tables[v]
                lrn[v] = (X6.apply(dict(start_model=ms, end_model=me), t["ab"], kept[v], t["X59"], t["n"])["scenes"]
                          if len(t["ab"]) else cv.scenes_from_keep(t, kept[v]))
        learned.append(lrn)
    return pooled_rows(learned, vids, gt)


def b3_x6_r04(tables, vids, gt, reps=10):
    """(r04's B3 (native spans) and X6(iii) rows with source groups, the out-of-fold B3 run they share)."""
    run = oofrun.run_arm(tables, vids, gt, common.source_groups(vids), reps=reps)
    native = [{v: cv.scenes_from_keep(tables[v], kept[v]) for v in vids} for kept in run["kept"]]
    return dict(B3_native=pooled_rows(native, vids, gt), B3_X6=x6_r04(tables, vids, gt, run)), run


def last_digit_noise(tables, vids, seed):
    """The same tables with every non-integer feature value moved by -1, 0 or +1 float32 step (about 1e-7 of its size),
    the size of difference another CPU or compiler makes. Equal values of a column move together, so ties stay ties."""
    rng = np.random.default_rng(seed); use = [v for v in vids if len(tables[v]["ab"])]
    X = np.concatenate([tables[v]["X59"] for v in use]).astype(np.float32)
    for c in range(X.shape[1]):
        ok = np.isfinite(X[:, c]); w, inv = np.unique(X[ok, c], return_inverse=True)
        if (w == np.round(w)).all():
            continue                                          # flags and integer lengths have no rounding error
        step = np.where(w == 0, 0, rng.integers(-1, 2, len(w)))
        X[ok, c] = np.where(step == 0, w, np.nextafter(w, np.where(step > 0, np.inf, -np.inf).astype(np.float32)))[inv]
    out = dict(tables); at = 0
    for v in use:
        k = len(tables[v]["ab"]); out[v] = dict(tables[v], X59=X[at:at + k]); at += k
    return out


# Largest accepted |published - reproduced| of the X6 row, whatever the refit noise is (counts: 0.1% of the pooled events).
X6_LIMITS = dict(TP=22, FP=22, FN=22, grad_iou_mean=0.01, grad_iou_ge_05=0.02, grad_start_err_mean=0.05,
                 grad_end_err_mean=0.05, grad_pred_point_share=0.01)


def x6_refits(tables, vids, gt, run, n=10, log=print):
    """X6(iii) rows of ``n`` refits on tables that differ only by last-digit noise."""
    out = []
    for s in range(n):
        out.append(x6_r04(last_digit_noise(tables, vids, s), vids, gt, run))
        if log: log(f"X6 refit {s + 1}/{n}")
    return out


def x6_noise_check(got, want, refits, family_alpha=0.01):
    """Is the published X6 row one more draw of the same recipe? Per quantity: the published value must lie in the
    prediction interval of the refits (t interval, Bonferroni over the quantities) and within X6_LIMITS of ``got``."""
    from scipy.stats import t
    rows = []
    for k, lim in X6_LIMITS.items():
        x = np.array([got[k]] + [r[k] for r in refits], float); n = len(x)
        half = max(t.ppf(1 - family_alpha / (2 * len(X6_LIMITS)), n - 1) * x.std(ddof=1) * np.sqrt(1 + 1 / n), 1e-5)
        lo, hi = x.mean() - half, x.mean() + half
        rows.append(dict(quantity=k, published=want[k], reproduced=got[k], refit_min=x.min(), refit_max=x.max(), interval_low=lo,
                         interval_high=hi, limit=lim, ok=bool(lo <= want[k] <= hi and abs(want[k] - got[k]) <= lim)))
    return rows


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
