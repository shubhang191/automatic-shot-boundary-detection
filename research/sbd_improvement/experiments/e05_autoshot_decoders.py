"""E05: Is AutoShot's fixed decoder (runs of p > 0.296) leaving accuracy on the table?

Every decoder's parameters are chosen by grid search on the training videos of each grouped outer fold and applied once to
the test videos (10 fold seeds). Uses all 200 SHOT200 videos (only AutoShot's stored probabilities are needed).
  official   runs of p > 0.296 (the app; no parameters)
  global     runs of p > t, t chosen on training videos
  hysteresis runs of p > lo that contain at least one p > hi
  peaks      local maxima of p above t, at least d frames apart, each a hard cut (t, t+1)
  adaptive   per-video threshold t_v = clip(g * q99(p_v), lo, 0.296): lowers the threshold only for under-confident videos
  minshot    official runs, then the weaker of two cuts closer than m frames is dropped
"""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbdlab import data, scoring, stats

OUT = Path(__file__).resolve().parents[1] / "results"


def runs_mask(mask):
    return scoring.official_autoshot_scenes(mask.astype(np.float32), 0.5)


def dec_global(p, t): return runs_mask(p > t)


def dec_hyst(p, lo, hi):
    m = p > lo; out = np.zeros_like(m); i = 0; n = len(p)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]: j += 1
            if p[i:j + 1].max() > hi: out[i:j + 1] = True
            i = j + 1
        else:
            i += 1
    return runs_mask(out)


def dec_peaks(p, t, d):
    n = len(p); pk = np.zeros(n, bool)
    cand = np.where(p > t)[0]
    for i in cand[np.argsort(-p[cand], kind="stable")]:
        if not pk[max(0, i - d):i + d + 1].any(): pk[i] = True
    return runs_mask(pk)


def dec_adaptive(p, g, lo):
    t = float(np.clip(g * np.quantile(p, 0.99), lo, 0.296)); return runs_mask(p > t)


def dec_minshot(p, m):
    sc = scoring.official_autoshot_scenes(p)
    cuts = scoring.bounds_of_scenes(sc)
    if m <= 0 or len(cuts) < 2: return sc
    strength = [float(p[a:max(b, a + 1)].max()) for a, b in cuts]
    keep = [True] * len(cuts); changed = True
    while changed:
        changed = False; idx = [k for k in range(len(cuts)) if keep[k]]
        for x, y in zip(idx, idx[1:]):
            if cuts[y][0] - cuts[x][1] + 1 < m:
                keep[x if strength[x] < strength[y] else y] = False; changed = True; break
    return scoring.scenes_from_cuts([c for c, k in zip(cuts, keep) if k], len(p))


GRIDS = {
    "global": (dec_global, [(t,) for t in np.round(np.arange(0.10, 0.61, 0.02), 2)]),
    "hysteresis": (dec_hyst, [(lo, hi) for lo in (0.05, 0.10, 0.15, 0.20, 0.25) for hi in np.round(np.arange(0.30, 0.71, 0.05), 2)]),
    "peaks": (dec_peaks, [(t, d) for t in np.round(np.arange(0.10, 0.51, 0.04), 2) for d in (1, 2, 3, 5, 8)]),
    "adaptive": (dec_adaptive, [(g, lo) for g in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8) for lo in (0.05, 0.10, 0.15, 0.20)]),
    "minshot": (dec_minshot, [(m,) for m in (0, 2, 3, 4, 6, 8, 10, 12)]),
}


def main(repeats=10):
    gt = data.load_gt(); P = data.load_autoshot_probs(); vids = sorted(gt); groups = data.video_groups(vids)
    pr = {}
    for v in vids:
        n = data.n_frames(gt[v]); p = np.zeros(n, np.float32); m = min(n, len(P[v])); p[:m] = P[v][:m]
        pr[v] = P[v]           # decode the stored probabilities exactly as the app does (length as produced by AutoShot)
    official = {v: scoring.count(gt[v], scoring.official_autoshot_scenes(pr[v])) for v in vids}
    # every decoder's per-video counts for every grid point, computed once
    table = {}
    for name, (fn, grid) in GRIDS.items():
        for prm in grid:
            table[(name, prm)] = {v: scoring.count(gt[v], fn(pr[v], *prm)) for v in vids}
        print("grid", name, len(grid), flush=True)
    rows, chosen = [], []
    for rep in range(repeats):
        fold_of = stats.group_folds(groups, 5, seed=1000 + rep)
        for name, (fn, grid) in GRIDS.items():
            per = {}
            for f in range(5):
                tr = [v for v in vids if fold_of[v] != f]; te = [v for v in vids if fold_of[v] == f]
                best = max(grid, key=lambda prm: (scoring.f1(sum(table[(name, prm)][v] for v in tr)), -grid.index(prm)))
                chosen.append(dict(decoder=name, repeat=rep, fold=f, params=json.dumps([float(x) for x in best])))
                per.update({v: table[(name, best)][v] for v in te})
            b = stats.paired_bootstrap(per, official, groups); c = sum(per.values())
            rows.append(dict(decoder=name, repeat=rep, TP=c[0], FP=c[1], FN=c[2], F1=scoring.f1(c), delta=b["delta_f1"], lo=b["ci_low"], hi=b["ci_high"]))
    df = pd.DataFrame(rows); ch = pd.DataFrame(chosen)
    df.to_csv(OUT / "e05_autoshot_decoders_by_repeat.csv", index=False); ch.to_csv(OUT / "e05_chosen_params.csv", index=False)
    s = df.groupby("decoder", sort=False).agg(F1_mean=("F1", "mean"), F1_min=("F1", "min"), F1_max=("F1", "max"), d_mean=("delta", "mean"),
          d_min=("delta", "min"), d_max=("delta", "max"), lo_min=("lo", "min"), hi_max=("hi", "max"),
          repeats_ci_above0=("lo", lambda x: int((x > 0).sum())), repeats_ci_below0=("hi", lambda x: int((x < 0).sum()))).reset_index()
    c0 = sum(official.values())
    s.to_csv(OUT / "e05_autoshot_decoders_summary.csv", index=False)
    # in-sample best of each family (what tuning on all of SHOT200 would report) - shown only to measure optimism
    ins = [dict(decoder=name, best_params=json.dumps([float(x) for x in max(grid, key=lambda prm: scoring.f1(sum(table[(name, prm)].values())))]),
                in_sample_best_F1=max(scoring.f1(sum(table[(name, prm)].values())) for prm in grid)) for name, (fn, grid) in GRIDS.items()]
    pd.DataFrame(ins).to_csv(OUT / "e05_in_sample_best.csv", index=False)
    print("official", c0, round(scoring.f1(c0), 4)); pd.set_option("display.width", 250); print(s.round(4).to_string()); print(pd.DataFrame(ins).round(4).to_string())
    print(ch.groupby("decoder").params.agg(lambda x: x.value_counts().head(3).to_dict()).to_string())


if __name__ == "__main__":
    main()
