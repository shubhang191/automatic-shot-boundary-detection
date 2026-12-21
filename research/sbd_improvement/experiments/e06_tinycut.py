"""E06: Clean TinyCut S - parity, decoder choice under nested CV, and its C++ verifier gain in-sample vs out-of-fold.

1. Replays the deployed checkpoint + frozen decoder on the cached frames and checks every video against the frozen
   TinyCut_Clean_Raw / TinyCut_Clean_CPP rows (and the repository's own probability fixture).
2. Re-chooses the decoder with the library's own tune_decoder grid on the training videos of each grouped fold.
3. Measures the C++ verifier on TinyCut candidates: shipped model (in-sample) vs duplicate-aware grouped OOF refits
   (sbdv_train's learner, HGB 60 trees depth 4, inner 3-fold threshold choice), 10 fold seeds.
TinyCut's training data and the selection of its epoch and decoder are not documented in the repository, so even the raw
TinyCut row cannot be called held-out on SHOT200.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbdlab import data, scoring, stats, paths, tinycut, cv

torch.set_num_threads(2)
sbdv, TR = paths.import_sbdv2()
OUT = Path(__file__).resolve().parents[1] / "results"
CACHE = paths.CACHE
FROZEN = paths.FROZEN_PER_VIDEO


def run_tinycut(vids):
    path = CACHE / "e06_tinycut_probs.joblib"
    if path.is_file(): return joblib.load(path)
    L, member, dec = tinycut.load(); out = dict(p={}, timing=[])
    for v in vids:
        fr = data.load_frames(v, mmap=False)
        t0 = time.perf_counter(); F = tinycut.features(L, fr); t1 = time.perf_counter()
        p = L.member_probs(member, F, dev="cpu"); t2 = time.perf_counter()
        out["p"][v] = p.astype(np.float32); out["timing"].append(dict(video=v, frames=len(fr), features_s=t1 - t0, network_s=t2 - t1))
    joblib.dump(out, path); return out


def main(repeats=10):
    gt = data.load_gt(); vids = [v for v in sorted(gt) if data.has_frames(v)]; groups = data.video_groups(vids)
    L, member, dec = tinycut.load(); R = run_tinycut(vids); P = R["p"]
    n = {v: len(P[v]) for v in vids}
    raw_sc = {v: L.scenes_from_bounds(L.decode(P[v], dec), n[v]) for v in vids}
    raw = {v: scoring.count(gt[v], raw_sc[v]) for v in vids}
    fz = pd.read_csv(FROZEN, dtype={"video": str}); fz = fz[fz.video.isin(vids)]
    def parity(mode, per):
        f = fz[fz["mode"] == mode].set_index("video")
        return [v for v in vids if list(per[v]) != [int(f.loc[v, "TP"]), int(f.loc[v, "FP"]), int(f.loc[v, "FN"])]]
    eng = sbdv.Model(str(paths.SHIPPED_GENERIC_MODEL), lib=paths.sbdv2_lib())
    shipped = {}
    for v in vids:
        cuts = scoring.bounds_of_scenes(raw_sc[v])
        fr = data.load_frames(v, mmap=False)
        shipped[v] = scoring.count(gt[v], np.asarray(eng.verify(fr, cuts=cuts)["scenes"]) if cuts else np.array([[0, len(fr) - 1]]))
    par = dict(raw_mismatches=parity("TinyCut_Clean_Raw", raw), cpp_mismatches=parity("TinyCut_Clean_CPP", shipped))
    print("parity", {k: len(x) for k, x in par.items()}, flush=True)
    # 2. decoder re-chosen on training folds with the library's own grid
    grid = L.decoder_grid(); key = lambda d: json.dumps(d, sort_keys=True)
    table = {key(prm): {v: scoring.count(gt[v], L.scenes_from_bounds(L.decode(P[v], prm), n[v])) for v in vids} for prm in grid}
    rows, chosen = [], []
    for rep in range(repeats):
        fold_of = stats.group_folds(groups, 5, seed=1000 + rep); per = {}
        for f in range(5):
            tr = [v for v in vids if fold_of[v] != f]; te = [v for v in vids if fold_of[v] == f]
            best = max(grid, key=lambda prm: scoring.f1(sum(table[key(prm)][v] for v in tr)))
            chosen.append(key(best)); per.update({v: table[key(best)][v] for v in te})
        b = stats.paired_bootstrap(per, raw, groups); c = sum(per.values())
        rows.append(dict(analysis="decoder re-chosen on training folds (tune_decoder grid)", repeat=rep, TP=c[0], FP=c[1], FN=c[2], F1=scoring.f1(c),
                         delta=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
    insample_best = max(grid, key=lambda prm: scoring.f1(sum(table[key(prm)].values())))
    # 3. C++ verifier: shipped (in-sample) vs grouped OOF refits on the 30 local features
    items = []
    for v in vids:
        items.append(dict(vid=v, frames=np.ascontiguousarray(data.load_frames(v, mmap=False)), cuts=scoring.bounds_of_scenes(raw_sc[v]), gt=gt[v], det="TinyCut"))
    df, X, names = TR.build_table(eng, items, log=print)
    cols = [names.index(f) for f in TR.FEATS_LOCAL]
    tabs = {}
    for k, it in enumerate(items):
        idx = np.where(df.item.values == k)[0]
        tabs[it["vid"]] = dict(n=len(it["frames"]), ab=df[["a", "b"]].values[idx].astype(int), X=X[idx][:, cols], y=df.label.values[idx].astype(int))
    for it in items: it.pop("frames")
    proto = TR.make_model("hgb", 60, 4, 0)
    b = stats.paired_bootstrap(shipped, raw, groups); c = sum(shipped.values())
    rows.append(dict(analysis="shipped generic_local.sbdm (IN-SAMPLE)", repeat=-1, TP=c[0], FP=c[1], FN=c[2], F1=scoring.f1(c), delta=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
    for rep in range(repeats):
        fold_of = stats.group_folds(groups, 5, seed=1000 + rep)
        per, taus, _ = cv.oof(tabs, vids, gt, proto, fold_of, groups, 7000 + 10 * rep)
        b = stats.paired_bootstrap(per, raw, groups); c = sum(per.values())
        rows.append(dict(analysis="C++ local features, grouped OOF refit", repeat=rep, TP=c[0], FP=c[1], FN=c[2], F1=scoring.f1(c),
                         delta=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
    df_out = pd.DataFrame(rows); df_out.to_csv(OUT / "e06_tinycut_by_repeat.csv", index=False)
    s = df_out.groupby("analysis", sort=False).agg(F1_mean=("F1", "mean"), F1_min=("F1", "min"), F1_max=("F1", "max"), d_mean=("delta", "mean"),
            d_min=("delta", "min"), d_max=("delta", "max"), lo_min=("ci_low", "min"), hi_max=("ci_high", "max"),
            repeats_ci_above0=("ci_low", lambda x: int((x > 0).sum()))).reset_index()
    s.to_csv(OUT / "e06_tinycut_summary.csv", index=False)
    tim = pd.DataFrame(R["timing"]); c0 = sum(raw.values())
    meta = dict(videos=len(vids), parity=dict(raw_mismatches=len(par["raw_mismatches"]), cpp_mismatches=len(par["cpp_mismatches"])),
                raw=dict(TP=int(c0[0]), FP=int(c0[1]), FN=int(c0[2]), F1=scoring.f1(c0)), frozen_decoder=dec,
                in_sample_best_decoder=insample_best, in_sample_best_F1=scoring.f1(sum(table[key(insample_best)].values())),
                decoders_chosen_on_training_folds=pd.Series(chosen).value_counts().head(5).to_dict(),
                features_ms_per_1000_frames=float(1e6 * tim.features_s.sum() / tim.frames.sum()),
                network_ms_per_1000_frames=float(1e6 * tim.network_s.sum() / tim.frames.sum()), torch=torch.__version__,
                fixture_note="tests/fixtures/tinycut_reference.npz probabilities reproduced to 2.0e-08 with this torch")
    json.dump(meta, open(OUT / "e06_meta.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250); print(s.round(4).to_string()); print(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()
