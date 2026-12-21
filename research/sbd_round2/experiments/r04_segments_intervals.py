"""R04 (X4, X6): segment-level evaluation, label agreement with TransVLM's re-annotation, and start/end interval
prediction. The SHOT200 point scorer stays the primary metric; everything here is reported separately from it.

X4  For each method and for both label sets (SHOT ground truth; TransVLM's independent re-annotation of the same videos):
    the official point scorer, TransVLM's own scorer (vendored transvlm_eval, 11 tolerances 0-0.5 s and their mean;
    case-level F1, time-level F1, mean absolute boundary error), recall by kind and the localisation of matched gradual
    events (temporal IoU of [a+1, b], start/end errors, share with IoU >= 0.5, share predicted as a point). Label
    agreement: TransVLM's labels scored against SHOT's. The 13 videos whose frame counts differ between sources are
    reported as a sensitivity subset.
X6  B3's out-of-fold decisions are kept fixed; only the spans of the kept transitions change: (i) point (m, m+1),
    (ii) native candidate spans (= B3), (iii) learned spans: out-of-fold HistGradientBoostingRegressor (absolute error)
    predicting the start and end offsets of the matched ground-truth transition from the B3 + gradual features.

Methods with 10 out-of-fold repetitions are scored per repetition; point counts are pooled over repetitions and
TransVLM-scorer figures averaged. Reads r03's cached runs. Aggregates go to results/r04_segments_intervals.json.
"""
import hashlib, json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r2lab import common, paths, persist_scores as PS, segments, stats2, tables
from r2lab.candidates import event_assignment
from r2lab.tables import load_persist
from sbdlab import cv, data, legacy, scoring

R03 = paths.CACHE2 / "r03"
OOF_ARMS = {"R0b": "B", "X2a": "B", "X3c": "B", "X5a": "B", "X5b": "BG", "E1": "B"}
TOLS_SHOWN = (0.0, 0.1, 0.5)


def tv_id(v):
    return hashlib.sha256(f"{v}.mp4".encode()).hexdigest()[:16]


def localisation(gt_scenes_by_v, pred_by_v, vids):
    rows = []
    for v in vids:
        for r in segments.event_table(gt_scenes_by_v[v], pred_by_v[v]):
            r["video"] = v; rows.append(r)
    return rows


def tv_summary(res):
    per_tol, mean = res
    out = {f"ttmean_{k}": mean[k] for k in ("cl_f1", "tl_f1", "abe_mabe", "cl_precision", "cl_recall")}
    for t in TOLS_SHOWN:
        out[f"tt{t:.2f}_cl_f1"] = per_tol[t]["cl_f1"]; out[f"tt{t:.2f}_tl_f1"] = per_tol[t]["tl_f1"]
    return out


def evaluate(pred_reps, vids, gt, tv_scenes, tv_segs, fps, nfr, keep=None):
    """pred_reps: list (one per repetition) of {video: scenes}. Returns metrics against SHOT and against TransVLM labels.
    keep (optional dict) receives the per-video counts per repetition for both label sets and the SHOT event rows."""
    out = {}
    for label, G in (("shot", {v: gt[v] for v in vids}), ("transvlm", tv_scenes)):
        per_reps, loc_rows, tvs = [], [], []
        for pr in pred_reps:
            per_reps.append({v: scoring.count(G[v], pr[v]) for v in vids})
            loc_rows += localisation(G, pr, vids) if label == "shot" else []
            if label == "shot":
                tvs.append(tv_summary(segments.transvlm({v: gt[v] for v in vids}, {v: pr[v] for v in vids}, fps, nfr)))
            else:
                from transvlm_eval.pipeline import score
                prs = {v: segments.time_segments(pr[v], fps[v]) for v in vids}
                tvs.append(tv_summary(score({v: tv_segs[v] for v in vids}, prs, {v: nfr[v] / fps[v] for v in vids})))
        m = common.micro_row(stats2.pool(per_reps))
        m.update({k: float(np.mean([t[k] for t in tvs if t[k] is not None])) for k in tvs[0]})
        if loc_rows:
            m.update(segments.summarise_events(loc_rows))
            df = pd.DataFrame(loc_rows); g = df[df.kind == "gradual"]
            for lo, hi in ((1, 4), (5, 10**6)):   # descriptive (post hoc): short vs long gradual transitions
                s = g[(g.gt_len >= lo) & (g.gt_len <= hi)]
                m[f"recall_gradual_len_{lo}_{'plus' if hi > 10**5 else hi}"] = float(s.hit.mean()) if len(s) else None
        out[label] = m
        if keep is not None:
            keep[label] = per_reps
            if loc_rows:
                keep["loc"] = loc_rows
    return out


def loc_ci(rows_a, rows_b, groups, n=5000):
    """Paired source-group bootstrap (A - B) of three localisation statistics of matched gradual SHOT events, pooled
    over repetitions: mean IoU, share with IoU >= 0.5, mean boundary error ((start + end error) / 2, frames)."""
    def agg(rows):
        df = pd.DataFrame(rows); g = df[(df.kind == "gradual") & (df.hit == 1)]
        return {v: np.array([d.iou.sum(), (d.iou >= 0.5).sum(), ((d.start_err + d.end_err) / 2).sum(), len(d)])
                for v, d in g.groupby("video")}
    A, B = agg(rows_a), agg(rows_b)
    gids = sorted(set(groups.values())); gi = {g: i for i, g in enumerate(gids)}
    MA = np.zeros((len(gids), 4)); MB = np.zeros((len(gids), 4))
    for v, g in groups.items():
        if v in A: MA[gi[g]] += A[v]
        if v in B: MB[gi[g]] += B[v]

    def stat(M):
        return np.stack([M[..., 0] / M[..., 3], M[..., 1] / M[..., 3], M[..., 2] / M[..., 3]], -1)
    obs = stat(MA.sum(0)) - stat(MB.sum(0))
    idx = np.random.default_rng(stats2.BOOT_SEED).integers(0, len(gids), (n, len(gids)))
    d = stat(MA[idx].sum(1)) - stat(MB[idx].sum(1))
    lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    return {k: dict(a=float(stat(MA.sum(0))[i]), b=float(stat(MB.sum(0))[i]), delta=float(obs[i]), ci_low=float(lo[i]),
                    ci_high=float(hi[i])) for i, k in enumerate(("iou_mean", "iou_ge_05_share", "mean_boundary_error_frames"))}


def main():
    common.check_frozen()
    vids = common.video_list(); gt = data.load_gt(); P = data.load_autoshot_probs(); groups = common.source_groups(vids)
    G = json.load(open(paths.TRANSVLM_LABELS / "ground_truth.json")); V = json.load(open(paths.TRANSVLM_LABELS / "videos.json"))
    T = tables.build()
    nfr = {v: T["B"][v]["n"] for v in vids}
    fps = {v: float(V[tv_id(v)]["fps"]) for v in vids}
    tv_segs = {v: G[tv_id(v)]["segments"] for v in vids}
    tv_scenes = {v: segments.frames_from_time_segments(tv_segs[v], fps[v], nfr[v]) for v in vids}
    mismatch = sorted(v for v in vids if len({V[tv_id(v)]["num_frames"], data.n_frames(gt[v]), nfr[v]}) > 1)
    res = dict(videos=len(vids), mismatch_videos=len(mismatch), conventions=dict(
        frame_to_time="transition (a, b) -> [(a+1)/fps, b/fps]; hard cut = zero-length interval",
        time_to_frame="TransVLM segment [s, e] -> (round(s*fps) - 1, max(round(e*fps), a+1))",
        durations="cache frame count / fps (TransVLM videos.json fps), same for every method and both label sets"))

    # label agreement: TransVLM labels as predictions against SHOT, on all 200 videos and on the 191 used here
    allv = sorted(gt); nall = {v: data.n_frames(gt[v]) for v in allv}; fall = {v: float(V[tv_id(v)]["fps"]) for v in allv}
    tv_all = {v: segments.frames_from_time_segments(G[tv_id(v)]["segments"], fall[v], nall[v]) for v in allv}
    agree = {}
    for name, vv in (("all_200", allv), ("cached_191", vids), ("cached_191_without_mismatch", [v for v in vids if v not in mismatch])):
        per = {v: scoring.count(gt[v], tv_all[v]) for v in vv}
        m = common.micro_row(per)
        rows = localisation({v: gt[v] for v in vv}, tv_all, vv); m.update(segments.summarise_events(rows))
        from transvlm_eval.pipeline import score
        m.update(tv_summary(score({v: segments.time_segments(gt[v], fall[v]) for v in vv}, {v: G[tv_id(v)]["segments"] for v in vv},
                                  {v: nall[v] / fall[v] for v in vv})))
        m.update(shot_events=int(sum(len(gt[v]) - 1 for v in vv)), transvlm_segments=int(sum(len(G[tv_id(v)]["segments"]) for v in vv)))
        agree[name] = m
    res["label_agreement_transvlm_vs_shot"] = agree

    # methods
    methods = {}
    raw = {v: scoring.official_autoshot_scenes(P[v]) for v in vids}
    methods["R0a AutoShot Raw"] = [raw]
    ps = {v: load_persist("crop_seed11", v)["probs"] for v in vids}
    methods["X1a PERSIST paper protocol (crop)"] = [{v: PS.paper_scenes(ps[v], 0.5) for v in vids}]
    methods["X1b PERSIST package decoder (crop)"] = [{v: PS.package_scenes(ps[v], 0.5) for v in vids}]
    runs = {a: joblib.load(R03 / f"{a}.joblib") for a in list(OOF_ARMS) + ["R0c"] if (R03 / f"{a}.joblib").is_file()}
    for a, key in OOF_ARMS.items():
        if a in runs:
            methods[f"{a} (out-of-fold)"] = [{v: cv.scenes_from_keep(T[key][v], runs[a]["kept"][r][v]) for v in vids} for r in range(common.REPS)]
    if "R0c" in runs:
        import e02_python_verifier_oof_audit as E2
        T2 = E2.build_tables(); ob = legacy.load_bundle("omni")
        methods["R0c OmniShotCut v1.5 + Python verifier (out-of-fold)"] = [
            {v: E2.scenes_of(T2["omni_v15"][v], runs["R0c"]["kept"][r][v], ob["snap_w"], T2["d"][v]) for v in vids} for r in range(common.REPS)]

    # X6: B3 decisions fixed, spans changed
    b3 = runs["R0b"]; TB = T["B"]
    point, learned = [], []
    for r in range(common.REPS):
        fo = b3["fold_of"][r]; pt, ln = {}, {}
        span_pred = {}
        for f in range(5):
            tr = [v for v in vids if fo[v] != f and len(TB[v]["ab"])]; te = [v for v in vids if fo[v] == f]
            X, ys, ye = [], [], []
            for v in tr:
                t = TB[v]; asg = event_assignment(t["ab"], gt[v])
                Xv = np.concatenate([t["X_cpp"], t["X_p"], t["X_flags"], t["X_gr"]], 1)
                for i, g in enumerate(asg):
                    if g is not None:
                        X.append(Xv[i]); ys.append(g[0] - t["ab"][i, 0]); ye.append(g[1] - t["ab"][i, 1])
            X = np.array(X)
            ms = HistGradientBoostingRegressor(loss="absolute_error", random_state=0).fit(X, ys)
            me = HistGradientBoostingRegressor(loss="absolute_error", random_state=0).fit(X, ye)
            for v in te:
                t = TB[v]
                if not len(t["ab"]):
                    span_pred[v] = np.zeros((0, 2), int); continue
                Xv = np.concatenate([t["X_cpp"], t["X_p"], t["X_flags"], t["X_gr"]], 1)
                a2 = t["ab"][:, 0] + np.round(ms.predict(Xv)).astype(int); b2 = t["ab"][:, 1] + np.round(me.predict(Xv)).astype(int)
                a2 = np.clip(a2, 0, t["n"] - 2); b2 = np.clip(np.maximum(b2, a2 + 1), 1, t["n"] - 1)
                span_pred[v] = np.stack([a2, b2], 1)
        for v in vids:
            t = TB[v]; keep = b3["kept"][r][v]
            if not len(t["ab"]):
                pt[v] = ln[v] = scoring.scenes_from_cuts([], t["n"]); continue
            k_ab = t["ab"][keep]; m = (k_ab[:, 0] + k_ab[:, 1]) // 2
            pt[v] = scoring.scenes_from_cuts([(int(x), int(x) + 1) for x in m], t["n"])
            ln[v] = scoring.scenes_from_cuts([tuple(map(int, x)) for x in span_pred[v][keep]], t["n"])
        point.append(pt); learned.append(ln)
    methods["X6(i) B3 decisions, point spans"] = point
    methods["X6(ii) B3 decisions, native spans (= R0b)"] = methods["R0b (out-of-fold)"]
    methods["X6(iii) B3 decisions, learned spans"] = learned

    res["methods"] = {}; kept = {}
    for name, reps in methods.items():
        kept[name] = {}
        res["methods"][name] = dict(all_191=evaluate(reps, vids, gt, tv_scenes, tv_segs, fps, nfr, keep=kept[name]))
        keep_v = [v for v in vids if v not in mismatch]
        res["methods"][name]["without_mismatch"] = evaluate([{v: r[v] for v in keep_v} for r in reps], keep_v, gt, tv_scenes, tv_segs, fps, nfr)
        s = res["methods"][name]["all_191"]
        print(f"{name:58s} SHOT F1 {s['shot']['F1']:.4f} TV F1 {s['transvlm']['F1']:.4f} | SHOT cl {s['shot']['ttmean_cl_f1']:.4f} tl {s['shot']['ttmean_tl_f1']:.4f}"
              f" mABE {s['shot']['ttmean_abe_mabe']:.3f} | gradIoU {s['shot'].get('grad_iou_mean', float('nan')):.3f} IoU>=.5 {s['shot'].get('grad_iou_ge_05', float('nan')):.3f}", flush=True)
    # paired comparisons under the second label set (do SHOT-label differences hold under TransVLM's labels?)
    def reps10(x):
        return x if len(x) == common.REPS else x * common.REPS
    pairs = [("R0b (out-of-fold)", "R0a AutoShot Raw"), ("X2a (out-of-fold)", "R0b (out-of-fold)"), ("X3c (out-of-fold)", "R0b (out-of-fold)"),
             ("X5a (out-of-fold)", "R0b (out-of-fold)"), ("E1 (out-of-fold)", "R0b (out-of-fold)"),
             ("R0c OmniShotCut v1.5 + Python verifier (out-of-fold)", "R0b (out-of-fold)"),
             ("X6(iii) B3 decisions, learned spans", "X6(ii) B3 decisions, native spans (= R0b)")]
    res["paired_under_both_label_sets"] = {}
    for a, b in pairs:
        if a in kept and b in kept:
            res["paired_under_both_label_sets"][f"{a} vs {b}"] = {
                lab: {k: v for k, v in common.compare(reps10(kept[a][lab]), reps10(kept[b][lab]), groups).items() if k != "delta_by_rep"}
                for lab in ("shot", "transvlm")}
    # X6: localisation of matched gradual events, paired group-bootstrap CIs
    res["x6_localisation_ci"] = {
        "X6(iii) learned vs X6(ii) native": loc_ci(kept["X6(iii) B3 decisions, learned spans"]["loc"], kept["X6(ii) B3 decisions, native spans (= R0b)"]["loc"], groups),
        "X6(i) point vs X6(ii) native": loc_ci(kept["X6(i) B3 decisions, point spans"]["loc"], kept["X6(ii) B3 decisions, native spans (= R0b)"]["loc"], groups)}
    # ranking agreement between the two label sets (descriptive)
    from scipy.stats import kendalltau
    names = [n for n in res["methods"] if not n.startswith("X6(ii)")]
    for metric in ("F1", "ttmean_cl_f1"):
        a = [res["methods"][n]["all_191"]["shot"][metric] for n in names]; b = [res["methods"][n]["all_191"]["transvlm"][metric] for n in names]
        kt = kendalltau(a, b)
        res[f"rank_agreement_{metric}"] = dict(kendall_tau=float(kt.statistic), p=float(kt.pvalue), methods=names)
    res["mismatch_video_ids_note"] = "13 videos whose frame counts differ between the cache, the SHOT ground truth and TransVLM's videos.json"
    common.write_json("r04_segments_intervals.json", res)
    common.check_frozen()
    print(json.dumps(common.jsonable(agree), indent=1)[:3000])


if __name__ == "__main__":
    main()
