"""E04: Can better candidates, detector-score features or AutoShot+OmniShotCut fusion beat the existing AutoShot verifier
out-of-fold?

All arms use the same learner (a clone of the shipped Python verifier's HistGradientBoostingClassifier), the same
duplicate-aware grouped 5-fold splits (10 seeds), labels from the repository rule, and thresholds chosen on training
videos only. Arms differ only in the candidates and the features:
  A0  idea12 refit: AutoShot runs p>0.10, the 43 shipped Python features (the existing best design; = E02)
  A1  same candidates, the C++ SBDV2 30 local features only (detector-agnostic)
  A2  same candidates, C++ 30 + 6 AutoShot score features (detector evidence)
  A3  same candidates, the 43 Python features + C++ 30 + 6 score features (feature union)
  B1  A2 features, candidates + frame-difference rescue peaks (the OmniShotCut verifier's rescue rule) with source flags
  C1  B1 + OmniShotCut v1.5 boundaries, merged into one candidate per event, + agreement and Omni label features (fusion)
  C2  C1 with event-aware labels (only the candidate nearest each real cut is a positive)
Exploratory: SHOT200 was used to design every arm's ingredients, so a positive result here needs the held-out set.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbdlab import data, scoring, stats, legacy, paths, cv

V1, V3, VO, R = legacy.modules()
sbdv, TR = paths.import_sbdv2()
OUT = Path(__file__).resolve().parents[1] / "results"
CACHE = paths.CACHE
from sbdlab.rescue_verifier import PFEATS, FLAGS, p_feats, merge   # one implementation, shared with the frozen prototype


def event_aware(ab, gt):
    """1 only for the candidate whose centre is nearest to each real cut it overlaps (one positive per real cut)."""
    y = np.zeros(len(ab), int)
    if not len(ab): return y
    c = ab.mean(1)
    for i in range(len(gt) - 1):
        ga, gb = int(gt[i][1]), int(gt[i + 1][0])
        hit = np.where((ab[:, 0] - 0.5 <= gb + 0.5) & (ab[:, 1] + 0.5 >= ga - 0.5))[0]
        if len(hit): y[hit[np.argmin(np.abs(c[hit] - (ga + gb) / 2))]] = 1
    return y


def build():
    path = CACHE / "e04_tables.joblib"
    if path.is_file(): return joblib.load(path)
    T2 = joblib.load(CACHE / "e02_tables.joblib"); vids = T2["vids"]
    gt = data.load_gt(); P = data.load_autoshot_probs(); o15 = data.load_omni("v15")
    eng = sbdv.Model(str(paths.SHIPPED_GENERIC_MODEL), lib=paths.sbdv2_lib())
    loc_ix = None; A = {k: {} for k in ("A", "B", "C")}; timing = []
    for i, v in enumerate(vids):
        fr = data.load_frames(v, mmap=False); n = len(fr); g = gt[v]
        p = np.zeros(n, np.float32); m = min(n, len(P[v])); p[:m] = P[v][:m]
        base = set(scoring.bounds_of_scenes(scoring.official_autoshot_scenes(P[v])))
        t2 = T2["autoshot"][v]; ab0 = t2["ab"]
        def cpp(ab):
            nonlocal loc_ix
            if not len(ab): return np.zeros((0, 30), np.float32)
            ab_, _, X, names = eng.features(fr, cuts=[tuple(map(int, x)) for x in ab], lenient=True)
            assert np.array_equal(np.asarray(ab_), np.asarray(ab)), "engine changed the candidate list"
            if loc_ix is None: loc_ix = [names.index(f) for f in TR.FEATS_LOCAL]
            return X[:, loc_ix]
        t0 = time.perf_counter(); Xc = cpp(ab0); t_cpp = time.perf_counter() - t0
        Xp = np.array([p_feats(p, a, b) for a, b in ab0], np.float32).reshape(-1, len(PFEATS))
        A["A"][v] = dict(n=n, ab=ab0, y=t2["y"], X_py=t2["X"], X_cpp=Xc, X_p=Xp)
        # B: + rescue peaks; C: + OmniShotCut boundaries; merged into one candidate per event
        sig = V3.frame_signals(fr.astype(np.float32) / 255.0, np.zeros(n, np.float32))
        asc = [dict(a=int(a), b=int(b), kind="as_base" if (int(a), int(b)) in base else "as_low", rank=0 if (int(a), int(b)) in base else 2) for a, b in ab0]
        resc = [dict(a=r["a"], b=r["b"], kind="rescue", rank=3) for r in VO.rescue_candidates(sig, asc, 4.0, 0.05)]
        om, _ = VO.omni_boundaries(o15[v]["predicted_ranges"], o15[v]["intra_labels"], o15[v]["inter_labels"])
        om = [dict(r, kind="omni", rank=1) for r in om if 0 <= r["a"] < r["b"] <= n - 1]
        for key, cl in (("B", asc + resc), ("C", asc + resc + om)):
            mc = merge(cl); ab = np.array([(r["a"], r["b"]) for r in mc], int).reshape(-1, 2)
            A[key][v] = dict(n=n, ab=ab, y=np.array([legacy.label(a, b, g) for a, b in ab], int), y_event=event_aware(ab, g),
                             X_cpp=cpp(ab), X_p=np.array([p_feats(p, a, b) for a, b in ab], np.float32).reshape(-1, len(PFEATS)),
                             X_flags=np.array([[r[f] for f in FLAGS] for r in mc], np.float32).reshape(-1, len(FLAGS)))
        timing.append(dict(video=v, frames=n, cpp_features_s=t_cpp, candidates=len(ab0)))
        if i % 40 == 0: print("built", i, flush=True)
    A["vids"] = vids; A["timing"] = timing
    joblib.dump(A, path); return A


def arm(A, key, parts, label="y"):
    return {v: dict(n=t["n"], ab=t["ab"], y=t[label], X=np.concatenate([t[p] for p in parts], 1) if len(t["ab"]) else np.zeros((0, 1)))
            for v, t in A[key].items()}


def main(repeats=10):
    A = build(); vids = A["vids"]; gt = data.load_gt(); P = data.load_autoshot_probs(); groups = data.video_groups(vids)
    proto = clone(legacy.load_bundle("autoshot")["parts"][0]["model"])
    arms = {"A0 idea12 refit (43 Python features)": arm(A, "A", ["X_py"]),
            "A1 C++ 30 local features": arm(A, "A", ["X_cpp"]),
            "A2 C++ 30 + AutoShot score features": arm(A, "A", ["X_cpp", "X_p"]),
            "A3 Python 43 + C++ 30 + score features": arm(A, "A", ["X_py", "X_cpp", "X_p"]),
            "B1 + rescue peaks (C++ + score + flags)": arm(A, "B", ["X_cpp", "X_p", "X_flags"]),
            "C1 + OmniShotCut v1.5 fusion (C++ + score + flags)": arm(A, "C", ["X_cpp", "X_p", "X_flags"]),
            "C2 fusion with event-aware labels": arm(A, "C", ["X_cpp", "X_p", "X_flags"], "y_event")}
    raw = {v: scoring.count(gt[v], scoring.official_autoshot_scenes(P[v])) for v in vids}
    rows, pv = [], []
    for rep in range(repeats):
        fold_of = stats.group_folds(groups, 5, seed=1000 + rep); per_arm = {}
        for name, tabs in arms.items():
            t0 = time.time(); per, taus, _ = cv.oof(tabs, vids, gt, proto, fold_of, groups, 7000 + 10 * rep); per_arm[name] = per
            assert all(per[v][0] + per[v][2] == len(gt[v]) - 1 for v in vids)
            b = stats.paired_bootstrap(per, raw, groups); bb = stats.paired_bootstrap(per, per_arm["A0 idea12 refit (43 Python features)"], groups)
            c = sum(per.values())
            rows.append(dict(arm=name, repeat=rep, TP=c[0], FP=c[1], FN=c[2], P=scoring.prf(c)[0], R=scoring.prf(c)[1], F1=scoring.f1(c),
                             d_vs_raw=b["delta_f1"], lo_vs_raw=b["ci_low"], hi_vs_raw=b["ci_high"],
                             d_vs_A0=bb["delta_f1"], lo_vs_A0=bb["ci_low"], hi_vs_A0=bb["ci_high"], taus=json.dumps(taus),
                             candidates=int(sum(len(tabs[v]["ab"]) for v in vids)), fit_s=round(time.time() - t0, 1)))
            for v in vids: pv.append(dict(arm=name, repeat=rep, video=v, TP=per[v][0], FP=per[v][1], FN=per[v][2]))
        print("repeat", rep, flush=True)
    df = pd.DataFrame(rows); OUT.mkdir(exist_ok=True); df.to_csv(OUT / "e04_arms_by_repeat.csv", index=False)
    pd.DataFrame(pv).to_csv(CACHE / "e04_per_video.csv", index=False)
    c0 = sum(raw.values())
    s = df.groupby("arm", sort=False).agg(F1_mean=("F1", "mean"), F1_min=("F1", "min"), F1_max=("F1", "max"), P=("P", "mean"), R=("R", "mean"),
          d_raw_mean=("d_vs_raw", "mean"), d_raw_min=("d_vs_raw", "min"), d_raw_max=("d_vs_raw", "max"), lo_raw_min=("lo_vs_raw", "min"),
          repeats_ci_above0_vs_raw=("lo_vs_raw", lambda x: int((x > 0).sum())), d_A0_mean=("d_vs_A0", "mean"), d_A0_min=("d_vs_A0", "min"),
          d_A0_max=("d_vs_A0", "max"), repeats_ci_above0_vs_A0=("lo_vs_A0", lambda x: int((x > 0).sum())),
          repeats_ci_below0_vs_A0=("hi_vs_A0", lambda x: int((x < 0).sum())), candidates=("candidates", "first")).reset_index()
    s.to_csv(OUT / "e04_arms_summary.csv", index=False)
    tim = pd.DataFrame(A["timing"])
    json.dump(dict(raw_autoshot=dict(TP=int(c0[0]), FP=int(c0[1]), FN=int(c0[2]), F1=scoring.f1(c0)), videos=len(vids),
                   cpp_features_ms_per_1000_frames=float(1e6 * tim.cpp_features_s.sum() / tim.frames.sum())),
              open(OUT / "e04_meta.json", "w"), indent=1)
    pd.set_option("display.width", 250); print(s.round(4).to_string())


if __name__ == "__main__":
    main()
