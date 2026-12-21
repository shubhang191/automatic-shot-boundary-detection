"""E03: Where are the recall ceilings? Oracle coverage of the ground-truth transitions by each candidate source.

A verifier can only keep or drop candidates, so the share of ground-truth transitions that at least one candidate
overlaps (with the official 2-frame tolerance) is an upper bound on its recall. This measures that ceiling for every
candidate source the repository uses, and for their unions, split by hard cuts and gradual transitions.
Exploratory: no model is fitted here, but SHOT200 is the development set.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbdlab import data, scoring, legacy, paths

V1, V3, VO, R = legacy.modules()
_, TR = paths.import_sbdv2()
OUT = Path(__file__).resolve().parents[1] / "results"
T = joblib.load(paths.CACHE / "e02_tables.joblib")


def covered(gt_bounds, cands):
    if len(cands) == 0 or len(gt_bounds) == 0:
        return np.zeros(len(gt_bounds), bool)
    c = np.asarray(cands, float).reshape(-1, 2); g = np.asarray(gt_bounds, float).reshape(-1, 2)
    return ((c[None, :, 0] - 0.5 <= g[:, None, 1] + 0.5) & (c[None, :, 1] + 0.5 >= g[:, None, 0] - 0.5)).any(1)


def main():
    gt = data.load_gt(); P = data.load_autoshot_probs(); vids = T["vids"]
    rows, ev = [], []
    for v in vids:
        fr = data.load_frames(v, mmap=False); n = len(fr)
        gb = scoring.bounds_of_scenes(gt[v]); hard = np.array([b - a == 1 for a, b in gb], bool)
        src = {}
        src["AutoShot official (p>0.296)"] = scoring.bounds_of_scenes(scoring.official_autoshot_scenes(P[v]))
        src["AutoShot runs p>0.10 (idea12 candidates)"] = [tuple(x) for x in T["autoshot"][v]["ab"]]
        for key, name in (("omni_v15", "OmniShotCut v1.5"), ("omni_preview", "OmniShotCut Preview")):
            t = T[key][v]
            src[f"{name} boundaries"] = [tuple(x) for x, r in zip(t["ab"], t["rescue"]) if r == 0]
            src[f"{name} + rescue peaks"] = [tuple(x) for x in t["ab"]]
        src["Classic frame-difference (sbdv_train.classic_cuts)"] = [tuple(map(int, c)) for c in TR.classic_cuts(fr)]
        sig = V3.frame_signals(fr.astype(np.float32) / 255.0, np.zeros(n, np.float32))
        ex = [dict(a=int(a), b=int(b)) for a, b in src["AutoShot runs p>0.10 (idea12 candidates)"]]
        src["d1 rescue peaks not near AutoShot candidates"] = [(r["a"], r["b"]) for r in VO.rescue_candidates(sig, ex, 4.0, 0.05)]
        src["d1 rescue peaks, no cap, ratio>=3, min 0.03"] = [(r["a"], r["b"]) for r in VO.rescue_candidates(sig, ex, 3.0, 0.03, cap=10**6)]
        cov = {k: covered(gb, c) for k, c in src.items()}
        for k, c in src.items():
            rows.append(dict(video=v, source=k, frames=n, candidates=len(c), events=len(gb), hard=int(hard.sum()),
                             covered=int(cov[k].sum()), covered_hard=int(cov[k][hard].sum()), covered_gradual=int(cov[k][~hard].sum())))
        as_hit = scoring.match(gt[v], scoring.official_autoshot_scenes(P[v]))[1]
        for i in range(len(gb)):
            ev.append(dict(video=v, event=i, hard=bool(hard[i]), autoshot_hit=bool(as_hit[i]), **{k: bool(cov[k][i]) for k in src}))
    df = pd.DataFrame(rows); E = pd.DataFrame(ev)
    keys = list(dict.fromkeys(df.source))
    s = df.groupby("source").sum(numeric_only=True).loc[keys]
    s["coverage"] = s.covered / s.events; s["coverage_hard"] = s.covered_hard / s.hard
    s["coverage_gradual"] = s.covered_gradual / (s.events - s.hard); s["cands_per_1000_frames"] = 1000 * s.candidates / s.frames
    unions = {"AutoShot p>0.10 + Omni v1.5 boundaries": ["AutoShot runs p>0.10 (idea12 candidates)", "OmniShotCut v1.5 boundaries"],
              "AutoShot p>0.10 + d1 rescue peaks": ["AutoShot runs p>0.10 (idea12 candidates)", "d1 rescue peaks not near AutoShot candidates"],
              "AutoShot p>0.10 + Omni v1.5 + d1 rescue peaks": ["AutoShot runs p>0.10 (idea12 candidates)", "OmniShotCut v1.5 boundaries", "d1 rescue peaks not near AutoShot candidates"],
              "All sources": [k for k in keys]}
    urows = []
    for name, ks in unions.items():
        c = E[ks].any(axis=1)
        urows.append(dict(union=name, coverage=c.mean(), coverage_hard=c[E.hard].mean(), coverage_gradual=c[~E.hard].mean(),
                          candidates=int(df[df.source.isin(ks)].candidates.sum())))
    U = pd.DataFrame(urows)
    miss = E[~E.autoshot_hit]
    m = dict(autoshot_misses=int(len(miss)), misses_gradual=int((~miss.hard).sum()),
             **{f"misses_covered_by::{k}": int(miss[k].sum()) for k in keys})
    s.to_csv(OUT / "e03_candidate_coverage_by_source.csv"); U.to_csv(OUT / "e03_candidate_coverage_unions.csv", index=False)
    json.dump(m, open(OUT / "e03_autoshot_misses.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(s[["candidates", "cands_per_1000_frames", "events", "coverage", "coverage_hard", "coverage_gradual"]].round(4).to_string())
    print(U.round(4).to_string()); print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
