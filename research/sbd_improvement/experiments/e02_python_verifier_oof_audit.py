"""E02: How much of the Python verifiers' SHOT200 gain survives honest out-of-fold testing?

The 11-mode table's best row (AutoShot + Python verifier, F1 0.889) replays a bundle that was fitted on SHOT200. The
training notebooks are not in the repository, but the bundles store everything needed to refit the SAME model on the
SAME features: verifier_v15_idea12.joblib is one HistGradientBoostingClassifier on 43 features (no TCN part), and
omni_verifier_v15.joblib is one HistGradientBoostingClassifier with separate thresholds for OmniShotCut's own boundaries
and for rescue candidates, followed by a 3-frame snap. This script:
  1. replays both shipped bundles through the application's own entry points (verify3 / verify_omni) and checks the
     per-video counts against the frozen 11-mode results (parity),
  2. refits a clone of each bundle's model out-of-fold with duplicate-aware grouped 5-fold CV, choosing thresholds by an
     inner grouped 3-fold CV on the training videos only, repeated over 10 fold seeds,
  3. compares everything with the raw detector on the same videos with a grouped paired bootstrap.
Training labels use the repository's own rule (sbdv_train._label), because the notebooks' rule is not in the repo.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbdlab import data, scoring, stats, legacy, paths

V1, V3, VO, R = legacy.modules()
OUT = Path(__file__).resolve().parents[1] / "results"
CACHE = paths.CACHE
FROZEN = paths.FROZEN_PER_VIDEO
TAU = np.round(np.arange(0.2, 0.81, 0.05), 2)
TAU_R = np.round(np.arange(0.2, 0.81, 0.1), 2)


def build_tables():
    path = CACHE / "e02_tables.joblib"
    if path.is_file():
        return joblib.load(path)
    gt = data.load_gt(); P = data.load_autoshot_probs(); om = {"omni_v15": data.load_omni("v15"), "omni_preview": data.load_omni("preview")}
    vids = [v for v in sorted(gt) if data.has_frames(v)]
    ab, ob = legacy.load_bundle("autoshot"), legacy.load_bundle("omni")
    T = dict(vids=vids, autoshot={}, omni_v15={}, omni_preview={}, d={}, timing=[])
    for i, v in enumerate(vids):
        fr = data.load_frames(v, mmap=False); n = len(fr); g = gt[v]
        t0 = time.perf_counter(); cand, tab, _ = V3.build_inputs(P[v], fr, ab["base_thr"], ab["low_thr"]); t1 = time.perf_counter()
        sc, _ = V3.verify3(P[v], fr, ab); t2 = time.perf_counter()
        abs_ = np.array([(r["a"], r["b"]) for r in cand], int).reshape(-1, 2)
        T["autoshot"][v] = dict(n=n, ab=abs_, X=tab if tab is not None else np.zeros((0, len(V3.ALL_FEATS)), np.float32),
                                y=np.array([legacy.label(a, b, g) for a, b in abs_], int), shipped=scoring.count(g, sc))
        tim = dict(video=v, frames=n, autoshot_features_s=t1 - t0, autoshot_verify3_s=t2 - t1)
        for key in ("omni_v15", "omni_preview"):
            o = om[key][v]
            t0 = time.perf_counter()
            c = VO.build_candidates(o["predicted_ranges"], o["intra_labels"], o["inter_labels"], fr, None, ob["rescue"], ob["r_ratio"], ob["r_min"])
            t1 = time.perf_counter()
            sc, _ = VO.verify_omni(o["predicted_ranges"], o["intra_labels"], o["inter_labels"], fr, ob); t2 = time.perf_counter()
            abs_ = np.array([(r["a"], r["b"]) for r in c], int).reshape(-1, 2)
            T[key][v] = dict(n=n, ab=abs_, X=VO.table_of(c, ob["feats"]) if c else np.zeros((0, len(ob["feats"])), np.float32),
                             y=np.array([legacy.label(a, b, g) for a, b in abs_], int),
                             rescue=np.array([r["is_rescue"] for r in c], int), shipped=scoring.count(g, sc))
            tim[f"{key}_features_s"] = t1 - t0; tim[f"{key}_verify_s"] = t2 - t1
        T["d"][v] = legacy.frame_diff(fr); T["timing"].append(tim)
        if i % 40 == 0: print("tables", i, v, flush=True)
    joblib.dump(T, path)
    return T


def scenes_of(t, keep, snap_w, d):
    kept = [tuple(map(int, x)) for x in t["ab"][keep]]
    sc, _ = V1.build_scenes(kept, t["n"])
    if snap_w > 0 and len(sc) > 1:
        sc, _ = legacy.snap_with_diff(sc, d, w=snap_w)
    return sc


def counts_for(T, fam, vids, prob, thr_fn, snap_w, gt):
    out = {}
    for v in vids:
        t = T[fam][v]
        keep = prob[v] >= thr_fn(t) if len(t["ab"]) else np.zeros(0, bool)
        out[v] = scoring.count(gt[v], scenes_of(t, keep, snap_w, T["d"][v]))
    return out


def stack(T, fam, vids):
    Xs = [T[fam][v]["X"] for v in vids if len(T[fam][v]["ab"])]; ys = [T[fam][v]["y"] for v in vids if len(T[fam][v]["ab"])]
    return np.concatenate(Xs), np.concatenate(ys)


def choose(T, fam, vids, prob, gt, omni, snap_w, rescue_on):
    """Threshold(s) that maximise micro F1 over the given (training) videos."""
    best = (-1, None)
    for to in TAU:
        for tr in (TAU_R if (omni and rescue_on) else [np.inf if omni else None]):
            fn = (lambda t, to=to, tr=tr: np.where(t["rescue"] == 1, tr, to)) if omni else (lambda t, to=to: to)
            c = sum(counts_for(T, fam, vids, prob, fn, snap_w, gt).values()); s = scoring.f1(c)
            if s > best[0]: best = (s, (to, tr))
    return best[1]


def oof(T, fam, apply_fams, vids, gt, proto, fold_of, groups, inner_seed, omni=False, snap_w=0, rescue_on=True, fixed=None):
    """Outer grouped folds given by fold_of; inner grouped 3-fold threshold choice on the training videos only.
    fixed=(tau_o, tau_r) skips the threshold search (uses the shipped thresholds, which were chosen on SHOT200)."""
    res = {f: {} for f in apply_fams}; taus = []
    for f in sorted(set(fold_of.values())):
        tr = [v for v in vids if fold_of[v] != f]; te = [v for v in vids if fold_of[v] == f]
        if fixed is None:
            gl = sorted({groups[v] for v in tr}); perm = np.random.default_rng(inner_seed + f).permutation(len(gl))
            inner = {g: int(perm[i] % 3) for i, g in enumerate(gl)}; prob_in = {}
            for k in range(3):
                a = [v for v in tr if inner[groups[v]] != k]; b = [v for v in tr if inner[groups[v]] == k]
                m = clone(proto).fit(*stack(T, fam, a))
                for v in b:
                    prob_in[v] = m.predict_proba(T[fam][v]["X"])[:, 1] if len(T[fam][v]["ab"]) else np.zeros(0)
            to, trr = choose(T, fam, tr, prob_in, gt, omni, snap_w, rescue_on)
        else:
            to, trr = fixed
        if omni and not rescue_on: trr = np.inf
        taus.append((to, trr))
        m = clone(proto).fit(*stack(T, fam, tr))
        for af in apply_fams:
            prob = {v: (m.predict_proba(T[af][v]["X"])[:, 1] if len(T[af][v]["ab"]) else np.zeros(0)) for v in te}
            fn = (lambda t: np.where(t["rescue"] == 1, trr, to)) if omni else (lambda t: to)
            res[af].update(counts_for(T, af, te, prob, fn, snap_w, gt))
    return res, taus


def main(repeats=10):
    T = build_tables(); vids = T["vids"]; gt = data.load_gt(); P = data.load_autoshot_probs()
    om = {"omni_v15": data.load_omni("v15"), "omni_preview": data.load_omni("preview")}
    groups = data.video_groups(vids); ab, ob = legacy.load_bundle("autoshot"), legacy.load_bundle("omni")
    raw = {"autoshot": {v: scoring.count(gt[v], scoring.official_autoshot_scenes(P[v])) for v in vids}}
    for key in om:
        raw[key] = {v: scoring.count(gt[v], scoring.omni_to_gt_format(om[key][v]["predicted_ranges"], om[key][v]["intra_labels"])) for v in vids}
    # 1. parity with the frozen per-video results
    fz = pd.read_csv(FROZEN, dtype={"video": str}); fz = fz[fz.video.isin(vids)]
    parity = {}
    for fam, mode in (("autoshot", "AutoShot_Python"), ("omni_v15", "Omni_v15_Python"), ("omni_preview", "Omni_Preview_Python")):
        f = fz[fz["mode"] == mode].set_index("video")
        mism = [v for v in vids if list(T[fam][v]["shipped"]) != [int(f.loc[v, "TP"]), int(f.loc[v, "FP"]), int(f.loc[v, "FN"])]]
        parity[mode] = dict(videos=len(vids), mismatches=len(mism), first=mism[:5])
    print("parity", parity)
    rows = []
    def add(analysis, fam, rep, per, taus=None):
        b = stats.paired_bootstrap(per, raw[fam], groups); c = sum(per.values()); c0 = sum(raw[fam].values())
        assert all(per[v][0] + per[v][2] == len(gt[v]) - 1 for v in vids), "every ground-truth transition must be counted"
        rows.append(dict(analysis=analysis, detector=fam, repeat=rep, videos=len(per), raw_TP=c0[0], raw_FP=c0[1], raw_FN=c0[2],
                         raw_F1=scoring.f1(c0), ver_TP=c[0], ver_FP=c[1], ver_FN=c[2], ver_F1=scoring.f1(c),
                         delta=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"], taus=json.dumps(taus) if taus else ""))
    for fam in ("autoshot", "omni_v15", "omni_preview"):
        add("shipped bundle (IN-SAMPLE: fitted on SHOT200)", fam, -1, {v: T[fam][v]["shipped"] for v in vids})
    # apparent refit on these 191 videos, evaluated on the same videos (reproduces the in-sample effect for this code path)
    pa = clone(ab["parts"][0]["model"]); ix = [V3.ALL_FEATS.index(c) for c in ab["parts"][0]["cols"]]
    assert ix == list(range(len(V3.ALL_FEATS))), "idea12 uses all 43 features in order"
    po = clone(ob["models"][0])
    m = clone(pa).fit(*stack(T, "autoshot", vids))
    add("apparent refit on the same 191 videos (in-sample)", "autoshot", -1,
        counts_for(T, "autoshot", vids, {v: m.predict_proba(T["autoshot"][v]["X"])[:, 1] if len(T["autoshot"][v]["ab"]) else np.zeros(0) for v in vids}, lambda t: ab["tau"], 0, gt))
    m = clone(po).fit(*stack(T, "omni_v15", vids))
    for fam in ("omni_v15", "omni_preview"):
        add("apparent refit on the same 191 videos (in-sample)", fam, -1,
            counts_for(T, fam, vids, {v: m.predict_proba(T[fam][v]["X"])[:, 1] if len(T[fam][v]["ab"]) else np.zeros(0) for v in vids},
                       lambda t: np.where(t["rescue"] == 1, ob["tau_r"], ob["tau_o"]), ob["snap_w"], gt))
    for rep in range(repeats):
        fold_of = stats.group_folds(groups, 5, seed=1000 + rep); t0 = time.time()
        per, taus = oof(T, "autoshot", ["autoshot"], vids, gt, pa, fold_of, groups, 7000 + 10 * rep)
        add("grouped OOF, thresholds chosen on training folds", "autoshot", rep, per["autoshot"], taus)
        per, taus = oof(T, "autoshot", ["autoshot"], vids, gt, pa, fold_of, groups, 0, fixed=(ab["tau"], None))
        add("grouped OOF, shipped threshold 0.4 (chosen on SHOT200)", "autoshot", rep, per["autoshot"], taus)
        per, taus = oof(T, "omni_v15", ["omni_v15", "omni_preview"], vids, gt, po, fold_of, groups, 7000 + 10 * rep, omni=True, snap_w=ob["snap_w"])
        for fam in per: add("grouped OOF, thresholds chosen on training folds", fam, rep, per[fam], taus)
        per, taus = oof(T, "omni_v15", ["omni_v15", "omni_preview"], vids, gt, po, fold_of, groups, 0, omni=True, snap_w=ob["snap_w"],
                        fixed=(ob["tau_o"], ob["tau_r"]))
        for fam in per: add("grouped OOF, shipped thresholds .35/.5 (chosen on SHOT200)", fam, rep, per[fam], taus)
        # ablations of the OmniShotCut verifier's two extra mechanisms, same folds and threshold rule
        per, taus = oof(T, "omni_v15", ["omni_v15", "omni_preview"], vids, gt, po, fold_of, groups, 7000 + 10 * rep, omni=True, snap_w=0)
        for fam in per: add("ablation: grouped OOF without snap", fam, rep, per[fam], taus)
        per, taus = oof(T, "omni_v15", ["omni_v15", "omni_preview"], vids, gt, po, fold_of, groups, 7000 + 10 * rep, omni=True,
                        snap_w=ob["snap_w"], rescue_on=False)
        for fam in per: add("ablation: grouped OOF without rescue candidates", fam, rep, per[fam], taus)
        print("repeat", rep, round(time.time() - t0, 1), "s", flush=True)
    out = pd.DataFrame(rows); OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "e02_python_verifier_oof_audit.csv", index=False)
    summ = out.groupby(["analysis", "detector"]).agg(n=("ver_F1", "size"), ver_F1_mean=("ver_F1", "mean"), ver_F1_min=("ver_F1", "min"),
            ver_F1_max=("ver_F1", "max"), delta_mean=("delta", "mean"), delta_min=("delta", "min"), delta_max=("delta", "max"),
            ci_low_min=("ci_low", "min"), ci_high_max=("ci_high", "max")).reset_index()
    summ.to_csv(OUT / "e02_python_verifier_oof_summary.csv", index=False)
    tim = pd.DataFrame(T["timing"]); tim.to_csv(OUT / "e02_python_verifier_timing_per_video.csv", index=False)
    json.dump(dict(parity=parity, videos=len(vids), label_rule="sbdv_train._label (repository rule)",
                   timing_ms_per_1000_frames={c: float(1000 * tim[c].sum() / tim.frames.sum() * 1000) for c in tim.columns if c.endswith("_s")}),
              open(OUT / "e02_meta.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
