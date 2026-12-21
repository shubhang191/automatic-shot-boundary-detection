"""E01: How much of the shipped C++ verifier's SHOT200 gain survives honest out-of-fold testing?

The shipped generic_local.sbdm was fitted on SHOT200 candidates (third_party/sbdv2/RESULTS.md: "The exported model files
have seen all of SHOT"), so the eleven-mode C++ rows are in-sample. This script re-runs the repository's OWN out-of-fold
procedure (sbdv_train.cross_validate, unchanged) and an equivalent duplicate-aware, repeated version, on the videos
whose frame caches are available, and compares them with the shipped model on exactly the same videos.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbdlab import data, scoring, stats, paths

sbdv, TR = paths.import_sbdv2()
OUT = Path(__file__).resolve().parents[1] / "results"


def main(repeats=10):
    gt = data.load_gt(); P = data.load_autoshot_probs(); o15 = data.load_omni("v15")
    vids = [v for v in sorted(gt) if data.has_frames(v)]
    engine = sbdv.Model(str(paths.SHIPPED_GENERIC_MODEL), lib=paths.sbdv2_lib())
    items = []
    for v in vids:
        fr = np.ascontiguousarray(data.load_frames(v, mmap=False)); T = len(fr)
        cuts = {"AutoShot": scoring.bounds_of_scenes(scoring.official_autoshot_scenes(P[v])),
                "OmniShotCut": scoring.bounds_of_scenes(scoring.omni_to_gt_format(o15[v]["predicted_ranges"], o15[v]["intra_labels"])),
                "Classic": [tuple(map(int, c)) for c in TR.classic_cuts(fr)]}
        for det, c in cuts.items():
            items.append(dict(vid=v, frames=fr, cuts=c, gt=gt[v], det=det))
    df, X, names = TR.build_table(engine, items, log=print)
    dets = ["AutoShot", "OmniShotCut", "Classic"]
    rows = []
    # (1) shipped model, in-sample (it was fitted on these videos)
    shipped = {}
    for k, it in enumerate(items):
        T = len(it["frames"])
        if it["cuts"]:
            r = engine.verify(it["frames"], cuts=it["cuts"]); sc = np.asarray(r["scenes"])
        else:
            sc = np.array([[0, T - 1]])
        shipped.setdefault(it["det"], {})[it["vid"]] = scoring.count(it["gt"], sc)
    plain = {d: {it["vid"]: scoring.count(it["gt"], scoring.scenes_from_cuts(it["cuts"], len(it["frames"]))) for it in items if it["det"] == d} for d in dets}
    groups = data.video_groups(vids)
    for d in dets:
        b = stats.paired_bootstrap(shipped[d], plain[d], groups)
        c = sum(shipped[d].values()); c0 = sum(plain[d].values())
        rows.append(dict(analysis="shipped generic_local.sbdm (IN-SAMPLE: fitted on SHOT200)", detector=d, repeat=-1, videos=len(vids),
                         raw_TP=c0[0], raw_FP=c0[1], raw_FN=c0[2], raw_F1=scoring.f1(c0), ver_TP=c[0], ver_FP=c[1], ver_FN=c[2],
                         ver_F1=scoring.f1(c), delta=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
    # (2) the repository's own OOF routine, unchanged (random video folds, seed 0)
    res = TR.cross_validate(df, X, names, TR.FEATS_LOCAL, items, dets, dets, folds=5, seed=0, log=print)
    for d in dets:
        ver = TR.per_video(res["per"][d]["verified"], items, d); pla = TR.per_video(res["per"][d]["plain"], items, d)
        b = stats.paired_bootstrap(ver, pla, groups); c = sum(ver.values()); c0 = sum(pla.values())
        rows.append(dict(analysis="repo sbdv_train.cross_validate, unchanged (OOF, seed 0)", detector=d, repeat=0, videos=len(vids),
                         raw_TP=c0[0], raw_FP=c0[1], raw_FN=c0[2], raw_F1=scoring.f1(c0), ver_TP=c[0], ver_FP=c[1], ver_FN=c[2],
                         ver_F1=scoring.f1(c), delta=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
    dup = [v for grp in data.EXACT_DUPLICATE_GROUPS for v in grp]
    split_dup = len({res["fold_of"][v] for v in dup if v in res["fold_of"]}) > 1
    # (3) duplicate-aware grouping, repeated with different fold seeds (same model, features, threshold rule)
    vid_fold_cache = {}
    for rep in range(repeats):
        folds = stats.group_folds(groups, 5, seed=1000 + rep)
        res_r = cross_validate_grouped(TR, df, X, names, TR.FEATS_LOCAL, items, dets, folds)
        for d in dets:
            ver = TR.per_video(res_r["per"][d]["verified"], items, d); pla = TR.per_video(res_r["per"][d]["plain"], items, d)
            b = stats.paired_bootstrap(ver, pla, groups); c = sum(ver.values()); c0 = sum(pla.values())
            rows.append(dict(analysis="duplicate-aware grouped OOF (repeat)", detector=d, repeat=rep, videos=len(vids),
                             raw_TP=c0[0], raw_FP=c0[1], raw_FN=c0[2], raw_F1=scoring.f1(c0), ver_TP=c[0], ver_FP=c[1], ver_FN=c[2],
                             ver_F1=scoring.f1(c), delta=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
    out = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "e01_cpp_verifier_oof_audit.csv", index=False)
    summ = out[out.analysis.str.startswith("duplicate")].groupby("detector").agg(ver_F1_mean=("ver_F1", "mean"), ver_F1_min=("ver_F1", "min"),
            ver_F1_max=("ver_F1", "max"), delta_mean=("delta", "mean"), delta_min=("delta", "min"), delta_max=("delta", "max"),
            ci_low_min=("ci_low", "min"), ci_high_max=("ci_high", "max")).reset_index()
    summ.to_csv(OUT / "e01_cpp_verifier_oof_repeats_summary.csv", index=False)
    meta = dict(videos=len(vids), events=int(sum(len(gt[v]) - 1 for v in vids)), candidates=int(len(df)),
                positive_rate=float(df.label.mean()), repo_cv_split_exact_duplicates_across_folds=bool(split_dup),
                repo_cv_fold_taus=res["taus"], note="frames available for 191/200 videos (9 caches exceed the Drive connector's 10 MB limit)")
    json.dump(meta, open(OUT / "e01_meta.json", "w"), indent=1, default=float)
    print(out.round(4).to_string()); print(summ.round(4).to_string()); print(meta)


def cross_validate_grouped(TR, df, X, names, feats, items, dets, fold_of_vid, folds=5, grid=np.arange(0.2, 0.81, 0.05)):
    """Same procedure as sbdv_train.cross_validate (HGB 60x4, inner 3-fold threshold choice on training videos only),
    but the outer folds are given (grouped so duplicates never straddle train/test) and the inner folds are also grouped."""
    cols = [names.index(f) for f in feats]; Xf = X[:, cols]; y = df.label.values
    fv = df.vid.map(fold_of_vid).values; prob = np.full(len(df), np.nan); tau_of_row = np.full(len(df), np.nan)
    groups = data.video_groups(sorted(set(df.vid)))
    for f in range(folds):
        tr = fv != f; te = fv == f
        tr_groups = sorted(set(groups[v] for v in df.vid[tr])); inner = {g: i % 3 for i, g in enumerate(tr_groups)}
        iv = df.vid.map(lambda v: inner.get(groups[v], -1)).values; oof = np.full(len(df), np.nan)
        for g in range(3):
            a = tr & (iv != g); b = tr & (iv == g)
            if a.sum() and b.sum(): oof[b] = TR._fit(Xf[a], y[a], "hgb", 60, 4, 0).predict_proba(Xf[b])[:, 1]
        best, tau = -1, 0.5
        for t in grid:
            keep = np.where(np.isnan(oof), True, oof >= t)
            c = sum(TR.counts_by_item(df, keep & tr, items, dets).values()); s = TR.f1(c)
            if s > best: best, tau = s, float(t)
        prob[te] = TR._fit(Xf[tr], y[tr], "hgb", 60, 4, 0).predict_proba(Xf[te])[:, 1]; tau_of_row[te] = tau
    keep = np.where(np.isnan(prob), False, prob >= tau_of_row)
    res = dict(per={})
    for d in dets:
        ver = TR.counts_by_item(df, keep & (df.det == d).values, items, d); pla = TR.counts_by_item(df, np.ones(len(df), bool), items, d)
        TR.check_totals(ver, items, d); TR.check_totals(pla, items, d)
        res["per"][d] = dict(verified=ver, plain=pla)
    return res


if __name__ == "__main__":
    main()
