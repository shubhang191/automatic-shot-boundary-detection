"""E09: Where do the detectors and verifiers fail? Per-subgroup F1 and hard/gradual recall (191 videos, exploratory).

Video properties are measured from the 48x27 frames (motion = median frame difference, brightness, contrast, length) or
from the ground truth (cut density, presence of gradual transitions); subgroups are terciles. Verifier rows are
out-of-fold (seed 0 of E04b/E08 folds, thresholds chosen on training videos only)."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbdlab import data, scoring, stats, legacy, cv, paths
import e04_candidates_features_fusion as E4

OUT = Path(__file__).resolve().parents[1] / "results"
CACHE = paths.CACHE
MISMATCH = ["27109494185", "48168996848", "49056150592", "50226319770", "50571672955", "51017299441", "51853218995",
            "51923935135", "52344741598", "52459332798", "52541409045"]


def main():
    gt = data.load_gt(); P = data.load_autoshot_probs(); o15 = data.load_omni("v15")
    A = E4.build(); vids = A["vids"]; groups = data.video_groups(vids)
    tc = joblib.load(CACHE / "e06_tinycut_probs.joblib")["p"]
    import sbdlab.tinycut as TC
    L, member, dec = TC.load()
    scenes = {"AutoShot raw": {v: scoring.official_autoshot_scenes(P[v]) for v in vids},
              "OmniShotCut v1.5 raw": {v: scoring.omni_to_gt_format(o15[v]["predicted_ranges"], o15[v]["intra_labels"]) for v in vids},
              "TinyCut raw": {v: L.scenes_from_bounds(L.decode(tc[v], dec), len(tc[v])) for v in vids}}
    proto = clone(legacy.load_bundle("autoshot")["parts"][0]["model"]); fold_of = stats.group_folds(groups, 5, seed=1000)
    for name, tabs in (("AutoShot + idea12 refit (OOF)", E4.arm(A, "A", ["X_py"])),
                       ("AutoShot + rescue verifier B3 (OOF)", E4.arm(A, "B", ["X_cpp", "X_p", "X_flags"], "y_event"))):
        per, taus, probs = cv.oof(tabs, vids, gt, proto, fold_of, groups, 7000)
        scenes[name] = {v: cv.scenes_from_keep(tabs[v], probs[v] >= taus[fold_of[v]] if len(tabs[v]["ab"]) else np.zeros(0, bool)) for v in vids}
    # video properties
    prop = []
    for v in vids:
        fr = data.load_frames(v); g = fr.mean(-1)
        d1 = np.abs(np.diff(g.astype(np.float32), axis=0)).mean((1, 2)) / 255 if len(fr) > 1 else np.zeros(1)
        kinds = scoring.event_kinds(gt[v])
        prop.append(dict(video=v, motion=float(np.median(d1)), brightness=float(g.mean() / 255), contrast=float(g.std() / 255), frames=len(fr),
                         cut_density=1000 * len(kinds) / len(fr), has_gradual=int("gradual" in kinds), mismatch=int(v in MISMATCH)))
    pr = pd.DataFrame(prop).set_index("video")
    for c in ("motion", "brightness", "contrast", "frames", "cut_density"):
        pr[c + "_tercile"] = pd.qcut(pr[c].rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)
    per = {m: {v: scoring.count(gt[v], s[v]) for v in vids} for m, s in scenes.items()}
    rows = []
    for col in ("motion_tercile", "brightness_tercile", "contrast_tercile", "frames_tercile", "cut_density_tercile", "has_gradual", "mismatch"):
        for val, sub in pr.groupby(col):
            vs = list(sub.index)
            for m in scenes:
                c = sum(per[m][v] for v in vs); f, lo, hi = stats.bootstrap_ci({v: per[m][v] for v in vs}, groups, 2000)
                rows.append(dict(property=col, value=str(val), videos=len(vs), events=int(c[0] + c[2]), method=m, TP=c[0], FP=c[1], FN=c[2],
                                 F1=f, ci_low=lo, ci_high=hi))
            b = stats.paired_bootstrap({v: per["AutoShot + rescue verifier B3 (OOF)"][v] for v in vs}, {v: per["AutoShot raw"][v] for v in vs}, groups, 2000)
            rows.append(dict(property=col, value=str(val), videos=len(vs), method="delta B3 - AutoShot raw", F1=b["delta_f1"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
    df = pd.DataFrame(rows); df.to_csv(OUT / "e09_subgroups.csv", index=False)
    # hard vs gradual recall per method
    kr = []
    for m, s in scenes.items():
        hit = {"hard": [0, 0], "gradual": [0, 0]}
        for v in vids:
            _, gh = scoring.match(gt[v], s[v])
            for k, h in zip(scoring.event_kinds(gt[v]), gh): hit[k][0] += int(h); hit[k][1] += 1
        c = sum(per[m].values())
        kr.append(dict(method=m, TP=c[0], FP=c[1], FN=c[2], F1=scoring.f1(c), hard_recall=hit["hard"][0] / hit["hard"][1], hard_events=hit["hard"][1],
                       gradual_recall=hit["gradual"][0] / hit["gradual"][1], gradual_events=hit["gradual"][1]))
    pd.DataFrame(kr).to_csv(OUT / "e09_recall_by_transition_kind.csv", index=False)
    pr.to_csv(CACHE / "e09_video_properties.csv")
    pd.set_option("display.width", 250); print(pd.DataFrame(kr).round(4).to_string())
    piv = df[df.method.isin(["AutoShot raw", "AutoShot + rescue verifier B3 (OOF)", "OmniShotCut v1.5 raw", "TinyCut raw", "delta B3 - AutoShot raw"])]
    print(piv.pivot_table(index=["property", "value"], columns="method", values="F1").round(3).to_string())


if __name__ == "__main__":
    main()
