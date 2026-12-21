"""R03: the pre-registered out-of-fold verifier arms (PREREGISTRATION.md sections 3-7) on 191 SHOT200 videos.

Every learned arm: clone of the round-1 B3 learner, 10 repetitions of source-grouped 5-fold CV (fold seeds 1000-1009),
threshold from an inner grouped 3-fold CV on the training videos (round-1 ``sbdlab.cv.oof``, unchanged), event-aware
labels. OmniShotCut arms follow round-1 E02 (its own learner, labels, two thresholds and snapping).

  R0a  AutoShot Raw                                   R0b  B3 recipe (reference of every primary comparison)
  R0c  OmniShotCut v1.5 + Python verifier             X2a  B3 + 10 PERSIST features              (P1)
  X2b  B3 candidates + PERSIST runs, X2a features     X2c  PERSIST runs + rescue peaks (PERSIST replaces AutoShot)
  X2d  OmniShotCut v1.5 verifier + 10 PERSIST features (vs R0c)
  X3c  B3 + 10 flow features                    (P3)  X5a  B3 + 13 gradual features              (P4 F1, P5 gradual recall)
  X5b  B3 candidates + gradual peaks, X5a features + in_grad
  S2a  X2a with PERSIST features from the full-frame variant (sensitivity; only if those outputs exist)
  E1   B3-all: B3 + PERSIST + flow + gradual features (exploratory)

Also: candidate coverage of every candidate set, candidate-level log-loss/AUC on identical candidates (X3b and the same
for X2a/X5a), flow-feature redundancy (X3a), high-motion false positives (X3d), Holm over P1-P5 and the decision rule.
Aggregates go to results/r03_verifier_arms.json; per-video counts and out-of-fold probabilities stay outside the repo.
"""
import sys, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r2lab import common, oofrun, paths, stats2, tables, candidates as C, flow, gradual
from sbdlab import cv, data, legacy, scoring

B3_PARTS = ["X_cpp", "X_p", "X_flags"]
PS = "X_ps_crop_seed11"
ARMS = {   # id: (table, feature blocks)
    "R0b": ("B", B3_PARTS),
    "X2a": ("B", B3_PARTS + [PS]),
    "X2b": ("BP", B3_PARTS + [PS]),
    "X2c": ("P", ["X_cpp", PS, "X_flags"]),
    "X3c": ("B", B3_PARTS + ["X_fl"]),
    "X5a": ("B", B3_PARTS + ["X_gr"]),
    "X5b": ("BG", B3_PARTS + ["X_gr"]),
    "E1": ("B", B3_PARTS + [PS, "X_fl", "X_gr"]),
    "S2a": ("B", B3_PARTS + ["X_ps_full_seed11"]),
}
NAMES = {"R0a": "AutoShot Raw", "R0b": "B3 recipe (out-of-fold)", "R0c": "OmniShotCut v1.5 + Python verifier (out-of-fold)",
         "X2a": "B3 + PERSIST features", "X2b": "B3 candidates + PERSIST runs", "X2c": "PERSIST runs + rescue peaks (P-B3)",
         "X2d": "OmniShotCut v1.5 verifier + PERSIST features", "X3c": "B3 + flow features", "X5a": "B3 + gradual features",
         "X5b": "B3 candidates + gradual peaks", "S2a": "B3 + PERSIST features (full-frame input)",
         "E1": "B3-all: B3 + PERSIST + flow + gradual (exploratory)"}
PRIMARY = {"P1": ("X2a", "f1"), "P2": ("X2b", "f1"), "P3": ("X3c", "f1"), "P4": ("X5a", "f1"), "P5": ("X5a", "grad_recall")}
OUT = paths.cache_dir("r03")


def coverage(T, vids, gt):
    """Candidate recall before verification: every candidate kept (official matching, by kind)."""
    rows = {}
    for key in ("B", "BP", "P", "BG"):
        per, kd, nc = {}, {}, 0
        for v in vids:
            t = T[key][v]; sc = cv.scenes_from_keep(t, np.ones(len(t["ab"]), bool)); nc += len(t["ab"])
            per[v] = scoring.count(gt[v], sc); kd[v] = common.kind_hits(gt[v], sc)
        m = stats2.micro(per); k = {x: sum(d[x] for d in kd.values()) for x in ("hard_hits", "hard_n", "grad_hits", "grad_n")}
        rows[key] = dict(candidates=nc, positives=int(sum(T[key][v]["y_event"].sum() for v in vids)), recall_all_kept=m["R"],
                         recall_hard=k["hard_hits"] / k["hard_n"], recall_gradual=k["grad_hits"] / k["grad_n"],
                         precision_all_kept=m["P"])
    return rows


def candidate_level(T, runs, a, b, vids, groups):
    """Log-loss/AUC of arm a vs arm b on identical candidates, stacked over repetitions (source-group bootstrap)."""
    y, pa, pb, cg = [], [], [], []
    key = ARMS[a][0]; assert key == ARMS[b][0]
    for r in range(common.REPS):
        for v in vids:
            t = T[key][v]
            if not len(t["ab"]): continue
            y.append(t["y_event"]); pa.append(runs[a]["probs"][r][v]); pb.append(runs[b]["probs"][r][v])
            cg.append(np.full(len(t["ab"]), groups[v], object))
    return stats2.candidate_level(np.concatenate(y), np.concatenate(pa), np.concatenate(pb), np.concatenate(cg))


def redundancy(T, vids, groups, block, names):
    """Out-of-fold R^2 of each feature in `block` predicted from the 46 B3 features (grouped 5-fold, rep-0 folds)."""
    fo = common.folds(groups, 0)
    X = {v: np.concatenate([T["B"][v][p] for p in B3_PARTS], 1) for v in vids if len(T["B"][v]["ab"])}
    Y = {v: T["B"][v][block] for v in X}
    out = {}
    for j, nm in enumerate(names):
        yt, yp = [], []
        for f in range(5):
            tr = [v for v in X if fo[v] != f]; te = [v for v in X if fo[v] == f]
            Xtr = np.concatenate([X[v] for v in tr]); ytr = np.concatenate([Y[v][:, j] for v in tr])
            ok = np.isfinite(ytr)
            m = HistGradientBoostingRegressor(random_state=0).fit(Xtr[ok], ytr[ok])
            for v in te:
                yy = Y[v][:, j]; ok2 = np.isfinite(yy)
                yt.append(yy[ok2]); yp.append(m.predict(X[v][ok2]))
        yt = np.concatenate(yt); yp = np.concatenate(yp)
        out[nm] = float(1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2))
    return out


def high_motion_fps(T, runs, vids, arms):
    """X3d: B3's out-of-fold false-positive candidates (kept, event label 0) in the top tercile of fl_ctx_mag, and how
    many of them each identical-candidate arm does not keep; plus each arm's own count in that region."""
    j = flow.FLOW_FEATS.index("fl_ctx_mag")
    fps = []
    for r in range(common.REPS):
        for v in vids:
            t = T["B"][v]
            if not len(t["ab"]): continue
            k = runs["R0b"]["kept"][r][v] & (t["y_event"] == 0)
            for i in np.flatnonzero(k):
                fps.append((r, v, int(i), float(t["X_fl"][i, j])))
    thr = float(np.quantile([x[3] for x in fps], 2 / 3))
    hi = [x for x in fps if x[3] >= thr]
    out = dict(threshold_fl_ctx_mag=thr, b3_fp_candidates_per_rep=len(fps) / common.REPS, b3_high_motion_fp_per_rep=len(hi) / common.REPS, arms={})
    for a in arms:
        removed = sum(int(not runs[a]["kept"][r][v][i]) for r, v, i, _ in hi)
        removed_all = sum(int(not runs[a]["kept"][r][v][i]) for r, v, i, _ in fps)
        own = 0
        for r in range(common.REPS):
            for v in vids:
                t = T["B"][v]
                if not len(t["ab"]): continue
                own += int((runs[a]["kept"][r][v] & (t["y_event"] == 0) & (t["X_fl"][:, j] >= thr)).sum())
        out["arms"][a] = dict(removed_high_motion_per_rep=removed / common.REPS, share_removed_high_motion=removed / max(len(hi), 1),
                              removed_any_fp_per_rep=removed_all / common.REPS, share_removed_any=removed_all / max(len(fps), 1),
                              own_high_motion_fp_per_rep=own / common.REPS)
    return out


def main():
    common.check_frozen()
    t_all = time.perf_counter()
    vids = common.video_list(); gt = data.load_gt(); P = data.load_autoshot_probs(); groups = common.source_groups(vids)
    T = tables.build()
    tables.add_persist(T, "crop_seed11")
    have_full = all(tables.load_persist("full_seed11", v) is not None for v in vids)
    if have_full:
        tables.add_persist(T, "full_seed11")
    res = dict(videos=len(vids), groups=len(set(groups.values())), reps=common.REPS, arms={}, comparisons={}, notes=[])
    runs = {}
    # R0a
    raw_sc = {v: scoring.official_autoshot_scenes(P[v]) for v in vids}
    runs["R0a"] = dict(per=[{v: scoring.count(gt[v], raw_sc[v]) for v in vids}] * common.REPS,
                       kinds=[{v: common.kind_hits(gt[v], raw_sc[v]) for v in vids}] * common.REPS)
    # learned B3-style arms
    for a, (key, parts) in ARMS.items():
        if a == "S2a" and not have_full:
            res["notes"].append("S2a skipped: full-frame PERSIST outputs missing"); continue
        f = OUT / f"{a}.joblib"
        if f.is_file():
            runs[a] = joblib.load(f); print("loaded", a, flush=True); continue
        t0 = time.perf_counter()
        runs[a] = oofrun.run_arm(tables.arm(T, key, parts), vids, gt, groups)
        runs[a]["seconds"] = time.perf_counter() - t0; runs[a]["features"] = parts; runs[a]["table"] = key
        joblib.dump(runs[a], f)
        print(a, f"{runs[a]['seconds']:.0f}s", common.micro_row(stats2.pool(runs[a]["per"])), flush=True)
    # OmniShotCut arms (round-1 E02 protocol)
    import e02_python_verifier_oof_audit as E2
    T2 = E2.build_tables(); ob = legacy.load_bundle("omni"); po = clone(ob["models"][0])
    Tx = dict(d=T2["d"], omni_v15=T2["omni_v15"], omni_p={})
    for v in vids:
        t = T2["omni_v15"][v]; tp = T["omni"][v]
        assert np.array_equal(t["ab"], tp["ab"])
        Tx["omni_p"][v] = dict(t, X=np.concatenate([t["X"], tp[PS]], 1) if len(t["ab"]) else np.zeros((0, t["X"].shape[1] + 10), np.float32))
    for a, fam in (("R0c", "omni_v15"), ("X2d", "omni_p")):
        f = OUT / f"{a}.joblib"
        if f.is_file():
            runs[a] = joblib.load(f); print("loaded", a, flush=True); continue
        t0 = time.perf_counter()
        runs[a] = oofrun.run_omni_arm(Tx, fam, vids, gt, groups, po, ob["snap_w"])
        runs[a]["seconds"] = time.perf_counter() - t0
        joblib.dump(runs[a], f)
        print(a, f"{runs[a]['seconds']:.0f}s", common.micro_row(stats2.pool(runs[a]["per"])), flush=True)
    # parity: the probability-keeping Omni loop equals round-1 E02.oof (repetition 0)
    per_e2, _ = E2.oof(T2, "omni_v15", ["omni_v15"], vids, gt, po, common.folds(groups, 0), groups, 7000, omni=True, snap_w=ob["snap_w"])
    assert all(np.array_equal(per_e2["omni_v15"][v], runs["R0c"]["per"][0][v]) for v in vids), "omni_oof differs from E02.oof"
    res["notes"].append("omni_oof reproduces round-1 E02.oof per-video counts exactly (repetition 0)")

    # per-arm summaries
    for a, r in runs.items():
        pooled = stats2.pool(r["per"]); m = common.micro_row(pooled)
        k = {x: sum(d[v][x] for d in r["kinds"] for v in vids) for x in ("hard_hits", "hard_n", "grad_hits", "grad_n")}
        m.update(name=NAMES[a], recall_hard=k["hard_hits"] / k["hard_n"], recall_gradual=k["grad_hits"] / k["grad_n"],
                 F1_by_rep=[round(scoring.f1(sum(p.values())), 5) for p in r["per"]],
                 seconds=r.get("seconds"), features=r.get("features"), table=r.get("table"))
        if "taus" in r and a not in ("R0c", "X2d"):
            m["taus"] = pd.Series([t for ts in r["taus"] for t in ts]).value_counts().sort_index().to_dict()
        res["arms"][a] = m
    # comparisons
    for a in runs:
        if a in ("R0a", "R0b"): continue
        ref = "R0c" if a == "X2d" else "R0b"
        res["comparisons"][f"{a} vs {ref}"] = common.compare(runs[a]["per"], runs[ref]["per"], groups, runs[a]["kinds"], runs[ref]["kinds"])
    for a in runs:
        if a == "R0a": continue
        res["comparisons"][f"{a} vs R0a"] = common.compare(runs[a]["per"], runs["R0a"]["per"], groups, runs[a]["kinds"], runs["R0a"]["kinds"])
    # primary family, Holm, decision rule
    pv = {}
    for pid, (a, what) in PRIMARY.items():
        c = res["comparisons"][f"{a} vs R0b"]
        pv[pid] = c["p_sign_flip"] if what == "f1" else c["p_grad_recall"]
    adj = stats2.holm(pv); prim = {}
    for pid, (a, what) in PRIMARY.items():
        c = res["comparisons"][f"{a} vs R0b"]
        if what == "f1":
            est, lo, hi, reps_pos = c["delta_f1"], c["ci_low"], c["ci_high"], c["reps_positive"]
        else:
            est, lo, hi, reps_pos = c["d_grad_recall"], c["d_grad_recall_lo"], c["d_grad_recall_hi"], c["grad_reps_positive"]
        ok = adj[pid] < 0.05 and lo > 0 and reps_pos >= 8
        prim[pid] = dict(arm=a, metric="micro F1" if what == "f1" else "gradual recall", estimate=est, ci_low=lo, ci_high=hi,
                         p=pv[pid], p_holm=adj[pid], reps_positive=reps_pos,
                         verdict="improvement" if ok else "no demonstrated improvement")
    res["primary"] = prim
    # coverage, candidate level, redundancy, high-motion FPs
    res["coverage"] = coverage(T, vids, gt)
    res["candidate_level"] = {f"{a} vs R0b": candidate_level(T, runs, a, "R0b", vids, groups) for a in ("X2a", "X3c", "X5a", "E1", "S2a") if a in runs}
    res["redundancy_r2"] = dict(flow=redundancy(T, vids, groups, "X_fl", flow.FLOW_FEATS),
                                persist_post_hoc=redundancy(T, vids, groups, PS, C.PS_FEATS),
                                gradual_post_hoc=redundancy(T, vids, groups, "X_gr", gradual.GRAD_FEATS))
    res["high_motion_fps"] = high_motion_fps(T, runs, vids, [a for a in ("X2a", "X3c", "X5a", "E1") if a in runs])
    res["seconds_total"] = time.perf_counter() - t_all
    common.write_json("r03_verifier_arms.json", res)
    rows = [dict(arm=a, rep=r, video=v, TP=int(p[v][0]), FP=int(p[v][1]), FN=int(p[v][2]), **{k: int(x) for k, x in runs[a]["kinds"][r][v].items()})
            for a in runs for r, p in enumerate(runs[a]["per"]) for v in vids]
    pd.DataFrame(rows).to_csv(common.per_video_dir() / "r03_verifier_arms_per_video.csv", index=False)
    common.check_frozen()
    for a, m in res["arms"].items():
        print(f"{a:4s} {m['name']:55s} P {m['P']:.4f} R {m['R']:.4f} F1 {m['F1']:.4f} hard {m['recall_hard']:.3f} grad {m['recall_gradual']:.3f}")
    for k, c in res["comparisons"].items():
        if k.endswith("R0a"): continue
        print(f"{k:12s} dF1 {c['delta_f1']:+.4f} [{c['ci_low']:+.4f},{c['ci_high']:+.4f}] p {c['p_sign_flip']:.4f} reps+ {c['reps_positive']}"
              f" FPrej {c['fp_rejection']:+.3f} dR {c['recall_change']:+.4f} dGradR {c.get('d_grad_recall', np.nan):+.4f}")
    for pid, x in prim.items():
        print(pid, x)


if __name__ == "__main__":
    main()
