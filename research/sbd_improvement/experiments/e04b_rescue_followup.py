"""E04b: follow-up to E04's best arm (B1, AutoShot candidates + frame-difference rescue peaks).

Written AFTER seeing E04, so this is a second look at the same development data, not a confirmation. Same learner, folds,
labels and threshold rule as E04. Arms:
  A0  idea12 refit (repeated for paired comparisons)
  B1  E04's arm, repeated
  B2  B1 + the 43 shipped Python features for AutoShot candidates (missing for rescue candidates; the learner handles NaN)
  B3  B1 with event-aware labels
Also measures how many rescue candidates the final decisions keep and how many of those are real cuts.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.base import clone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbdlab import data, scoring, stats, legacy, cv, paths
import e04_candidates_features_fusion as E4

OUT = Path(__file__).resolve().parents[1] / "results"
CACHE = paths.CACHE


def main(repeats=10):
    A = E4.build(); vids = A["vids"]; gt = data.load_gt(); P = data.load_autoshot_probs(); groups = data.video_groups(vids)
    proto = clone(legacy.load_bundle("autoshot")["parts"][0]["model"])
    # B tables with the idea12 features of AutoShot candidates (NaN for rescue candidates)
    for v, t in A["B"].items():
        a = A["A"][v]; idx = {tuple(map(int, x)): i for i, x in enumerate(a["ab"])}
        Xpy = np.full((len(t["ab"]), a["X_py"].shape[1] if len(a["ab"]) else 43), np.nan, np.float32)
        for i, x in enumerate(t["ab"]):
            j = idx.get(tuple(map(int, x)))
            if j is not None: Xpy[i] = a["X_py"][j]
        t["X_py"] = Xpy
    resc_col = E4.FLAGS.index("in_rescue")
    arms = {"A0 idea12 refit (43 Python features)": E4.arm(A, "A", ["X_py"]),
            "B1 + rescue peaks (C++ + score + flags)": E4.arm(A, "B", ["X_cpp", "X_p", "X_flags"]),
            "B2 B1 + 43 Python features (NaN for rescue)": E4.arm(A, "B", ["X_py", "X_cpp", "X_p", "X_flags"]),
            "B3 B1 with event-aware labels": E4.arm(A, "B", ["X_cpp", "X_p", "X_flags"], "y_event")}
    raw = {v: scoring.count(gt[v], scoring.official_autoshot_scenes(P[v])) for v in vids}
    rows, pv = [], []
    for rep in range(repeats):
        fold_of = stats.group_folds(groups, 5, seed=1000 + rep); per_arm = {}
        for name, tabs in arms.items():
            per, taus, probs = cv.oof(tabs, vids, gt, proto, fold_of, groups, 7000 + 10 * rep); per_arm[name] = per
            b = stats.paired_bootstrap(per, raw, groups); bb = stats.paired_bootstrap(per, per_arm["A0 idea12 refit (43 Python features)"], groups)
            c = sum(per.values()); kept_r = real_r = 0
            if name.startswith("B"):
                fold_tau = {v: taus[fold_of[v]] for v in vids}
                for v in vids:
                    t = A["B"][v]
                    if not len(t["ab"]): continue
                    k = (probs[v] >= fold_tau[v]) & (t["X_flags"][:, resc_col] == 1)
                    kept_r += int(k.sum()); real_r += int((k & (t["y"] == 1)).sum())
            rows.append(dict(arm=name, repeat=rep, TP=c[0], FP=c[1], FN=c[2], P=scoring.prf(c)[0], R=scoring.prf(c)[1], F1=scoring.f1(c),
                             d_vs_raw=b["delta_f1"], lo_vs_raw=b["ci_low"], hi_vs_raw=b["ci_high"], d_vs_A0=bb["delta_f1"], lo_vs_A0=bb["ci_low"],
                             hi_vs_A0=bb["ci_high"], rescue_kept=kept_r, rescue_kept_real=real_r, taus=json.dumps(taus)))
            for v in vids: pv.append(dict(arm=name, repeat=rep, video=v, TP=per[v][0], FP=per[v][1], FN=per[v][2]))
        print("repeat", rep, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "e04b_rescue_followup_by_repeat.csv", index=False)
    pd.DataFrame(pv).to_csv(CACHE / "e04b_per_video.csv", index=False)
    s = df.groupby("arm", sort=False).agg(F1_mean=("F1", "mean"), F1_min=("F1", "min"), F1_max=("F1", "max"), P=("P", "mean"), R=("R", "mean"),
          d_raw_mean=("d_vs_raw", "mean"), lo_raw_min=("lo_vs_raw", "min"), repeats_ci_above0_vs_raw=("lo_vs_raw", lambda x: int((x > 0).sum())),
          d_A0_mean=("d_vs_A0", "mean"), d_A0_min=("d_vs_A0", "min"), d_A0_max=("d_vs_A0", "max"),
          repeats_ci_above0_vs_A0=("lo_vs_A0", lambda x: int((x > 0).sum())), rescue_kept=("rescue_kept", "mean"),
          rescue_kept_real=("rescue_kept_real", "mean")).reset_index()
    s.to_csv(OUT / "e04b_rescue_followup_summary.csv", index=False)
    pd.set_option("display.width", 250); print(s.round(4).to_string())


if __name__ == "__main__":
    main()
