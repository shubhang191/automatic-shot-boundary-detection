"""R02 (X1): PERSIST as an independent detector on the 191 SHOT200 videos with frame caches, against AutoShot Raw.

  X1a  paper protocol on the crop variant (primary): p >= 0.5 on the paper's window coverage (centre 16 frames of every
       complete 64-frame window), scenes by the TransNetV2/AutoShot rule. Fidelity check against PERSIST's published
       F1 0.7953 on the AutoShot test set (200 videos decoded from MP4; ours: 191 videos from 48x27 caches).
  X1b  the persist_sbd package decoder at 0.5 (all frames).
  X1c  paper decoder, threshold chosen on the training videos of each outer fold (10 x source-grouped 5-fold,
       grid 0.05-0.95 step 0.05, micro F1), applied once to the test videos.
  X1d  X1a on the full-frame variant (sensitivity).
  X1e  (exploratory) X1a with the three-seed ensemble, only if its outputs exist.

All comparisons with AutoShot Raw are secondary (PREREGISTRATION.md section 4). Aggregates go to
results/r02_persist_detector.json; per-video counts go outside the repository.
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r2lab import common, persist_scores as PS, stats2
from r2lab.tables import load_persist
from sbdlab import data, scoring

GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def main():
    common.check_frozen()
    vids = common.video_list(); gt = data.load_gt(); P = data.load_autoshot_probs(); groups = common.source_groups(vids)
    raw_sc = {v: scoring.official_autoshot_scenes(P[v]) for v in vids}
    raw = {v: scoring.count(gt[v], raw_sc[v]) for v in vids}
    out = dict(videos=len(vids), events=int(sum(sum(raw[v][[0, 2]]) for v in vids)), methods={}, comparisons={})
    pv_rows = []

    def record(name, per, scenes=None, kinds=None, extra=None):
        m = common.micro_row(per)
        if scenes is not None:
            kinds = {v: common.kind_hits(gt[v], scenes[v]) for v in vids}
        if kinds is not None:
            k = {key: sum(d[key] for d in kinds.values()) for key in ("hard_hits", "hard_n", "grad_hits", "grad_n")}
            m.update(recall_hard=k["hard_hits"] / k["hard_n"], recall_gradual=k["grad_hits"] / k["grad_n"])
        m.update(extra or {})
        out["methods"][name] = m
        for v in vids:
            pv_rows.append(dict(method=name, video=v, TP=int(per[v][0]), FP=int(per[v][1]), FN=int(per[v][2])))

    record("R0a AutoShot Raw (p > 0.296)", raw, raw_sc)
    variants = [("crop_seed11", "X1a PERSIST paper protocol, crop (primary)"), ("full_seed11", "X1d PERSIST paper protocol, full"),
                ("crop_ensemble", "X1e PERSIST paper protocol, crop, 3-seed ensemble (exploratory)")]
    probs = {}
    for var, name in variants:
        z = {v: load_persist(var, v) for v in vids}
        if any(x is None for x in z.values()):
            print("skipping", var, "(outputs missing)"); continue
        probs[var] = {v: z[v]["probs"] for v in vids}
        sc = {v: PS.paper_scenes(probs[var][v], 0.5) for v in vids}
        per = {v: scoring.count(gt[v], sc[v]) for v in vids}
        cov = {v: PS.paper_mask(len(probs[var][v])) for v in vids}
        outside = sum(int(not (cov[v][min(a + 1, len(cov[v]) - 1)] or cov[v][a])) for v in vids
                      for a, b in scoring.bounds_of_scenes(gt[v]))
        record(name, per, sc, extra=dict(gt_events_outside_paper_coverage=outside))
        out["comparisons"][f"{name} vs R0a"] = common.compare([per], [raw], groups)

    # X1b: package decoder at 0.5 on the primary variant
    p = probs["crop_seed11"]
    sc_b = {v: PS.package_scenes(p[v], 0.5) for v in vids}
    per_b = {v: scoring.count(gt[v], sc_b[v]) for v in vids}
    record("X1b PERSIST package decoder 0.5, crop", per_b, sc_b)
    out["comparisons"]["X1b vs R0a"] = common.compare([per_b], [raw], groups)

    # X1c: out-of-fold threshold with the paper decoder (thresholds chosen on training videos only)
    t0 = time.perf_counter()
    table = {v: {t: scoring.count(gt[v], PS.paper_scenes(p[v], t)) for t in GRID} for v in vids}
    kinds_tab = {}
    per_reps, kinds_reps, chosen = [], [], []
    for rep in range(common.REPS):
        fo = common.folds(groups, rep); per = {}; kd = {}
        for f in sorted(set(fo.values())):
            tr = [v for v in vids if fo[v] != f]; te = [v for v in vids if fo[v] == f]
            best, thr = -1.0, float(GRID[0])
            for t in GRID:
                s = scoring.f1(sum(table[v][t] for v in tr))
                if s > best: best, thr = s, float(t)
            chosen.append(thr)
            for v in te:
                per[v] = table[v][thr]
                if (v, thr) not in kinds_tab:
                    kinds_tab[(v, thr)] = common.kind_hits(gt[v], PS.paper_scenes(p[v], thr))
                kd[v] = kinds_tab[(v, thr)]
        per_reps.append(per); kinds_reps.append(kd)
    pooled = stats2.pool(per_reps)
    kin = {v: {k: sum(kd[v][k] for kd in kinds_reps) for k in ("hard_hits", "hard_n", "grad_hits", "grad_n")} for v in vids}
    record("X1c PERSIST paper decoder, out-of-fold threshold, crop", pooled, kinds=kin,
           extra=dict(thresholds_chosen=pd.Series(chosen).value_counts().sort_index().to_dict(), seconds=round(time.perf_counter() - t0, 1)))
    out["comparisons"]["X1c vs R0a"] = common.compare(per_reps, [raw] * common.REPS, groups)
    # in-sample upper reference (threshold chosen on all 191 videos; NOT a generalisation result)
    best = max(GRID, key=lambda t: scoring.f1(sum(table[v][t] for v in vids)))
    out["in_sample_best_threshold_paper_decoder"] = dict(threshold=float(best), F1=scoring.f1(sum(table[v][best] for v in vids)),
                                                         note="chosen on the evaluation videos themselves; reference only")
    out["published"] = dict(PERSIST_F1_at_0_5=0.7953, TransNetV2_F1=0.7993,
                            note="PERSIST paper Table, AutoShot test set (200 videos from MP4); not the same input as here")
    common.write_json("r02_persist_detector.json", out)
    pd.DataFrame(pv_rows).to_csv(common.per_video_dir() / "r02_persist_detector_per_video.csv", index=False)
    common.check_frozen()
    for k, m in out["methods"].items():
        print(f"{k:70s} P {m['P']:.4f} R {m['R']:.4f} F1 {m['F1']:.4f}  hard {m.get('recall_hard', float('nan')):.3f} grad {m.get('recall_gradual', float('nan')):.3f}")
    for k, c in out["comparisons"].items():
        print(f"{k:70s} dF1 {c['delta_f1']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] p {c['p_sign_flip']:.4f}")


if __name__ == "__main__":
    main()
