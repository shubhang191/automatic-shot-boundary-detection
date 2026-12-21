"""E08: Do the out-of-fold verifier estimates change when videos that share footage (E07) are kept in the same fold?

Re-runs the E02 out-of-fold refits (AutoShot + Python verifier, OmniShotCut v1.5/Preview + Python verifier, thresholds
chosen on training videos) with two groupings, on the same 10 fold seeds:
  duplicates  only the exact duplicate pair is grouped (as in E01/E02)
  sources     every candidate source group found in E07 is grouped (13 groups, 30 videos)
and stores the per-video out-of-fold counts for later subgroup and power analyses.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbdlab import data, scoring, stats, legacy, paths
import e02_python_verifier_oof_audit as E2
from sklearn.base import clone

OUT = Path(__file__).resolve().parents[1] / "results"
CACHE = paths.CACHE


def main(repeats=10):
    T = E2.build_tables(); vids = T["vids"]; gt = data.load_gt(); P = data.load_autoshot_probs()
    om = {"omni_v15": data.load_omni("v15"), "omni_preview": data.load_omni("preview")}
    src_groups = json.load(open(OUT / "e07_shared_footage_groups.json"))["candidate_groups"]
    groupings = {"duplicates": data.video_groups(vids), "sources": data.video_groups(vids, extra_groups=src_groups)}
    ab, ob = legacy.load_bundle("autoshot"), legacy.load_bundle("omni")
    pa, po = clone(ab["parts"][0]["model"]), clone(ob["models"][0])
    raw = {"autoshot": {v: scoring.count(gt[v], scoring.official_autoshot_scenes(P[v])) for v in vids}}
    for key in om:
        raw[key] = {v: scoring.count(gt[v], scoring.omni_to_gt_format(om[key][v]["predicted_ranges"], om[key][v]["intra_labels"])) for v in vids}
    rows, pv = [], []
    for gname, groups in groupings.items():
        for rep in range(repeats):
            fold_of = stats.group_folds(groups, 5, seed=1000 + rep)
            res = {}
            per, _ = E2.oof(T, "autoshot", ["autoshot"], vids, gt, pa, fold_of, groups, 7000 + 10 * rep); res.update(per)
            per, _ = E2.oof(T, "omni_v15", ["omni_v15", "omni_preview"], vids, gt, po, fold_of, groups, 7000 + 10 * rep, omni=True, snap_w=ob["snap_w"]); res.update(per)
            for fam, perv in res.items():
                b = stats.paired_bootstrap(perv, raw[fam], groupings["sources"]); c = sum(perv.values())
                rows.append(dict(grouping=gname, detector=fam, repeat=rep, F1=scoring.f1(c), delta=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
                for v in vids: pv.append(dict(grouping=gname, detector=fam, repeat=rep, video=v, TP=perv[v][0], FP=perv[v][1], FN=perv[v][2]))
            print(gname, rep, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "e08_source_group_sensitivity_by_repeat.csv", index=False)
    pd.DataFrame(pv).to_csv(CACHE / "e08_per_video_oof.csv", index=False)
    s = df.groupby(["detector", "grouping"]).agg(F1_mean=("F1", "mean"), F1_min=("F1", "min"), F1_max=("F1", "max"), d_mean=("delta", "mean"),
          d_min=("delta", "min"), d_max=("delta", "max"), lo_min=("ci_low", "min"), repeats_ci_above0=("ci_low", lambda x: int((x > 0).sum()))).reset_index()
    s.to_csv(OUT / "e08_source_group_sensitivity_summary.csv", index=False)
    pd.set_option("display.width", 250); print(s.round(4).to_string())


if __name__ == "__main__":
    main()
