"""R07 (POST HOC, exploratory): two follow-ups written after seeing r03. Never used for claims; reported as post hoc.

PH1  "B3 + PERSIST runs without chaining". r03's X2b lost hard cuts that B3 found. Diagnosis (r03 output and the
     diagnostic in REPORT.md): with the pre-registered merge rule, PERSIST runs chain neighbouring B3 candidates into
     one group (362 of B3's 2,979 candidates change span or vanish), so closely spaced cuts collapse into one
     candidate. PH1 keeps B3's candidate list intact: a PERSIST run becomes a new candidate only when no B3 candidate
     lies within 2 frames of it; otherwise it only sets the in_ps_* flags of the B3 candidate it touches.
     Features as X2b. Question: do PERSIST proposals add anything once they cannot disturb B3's candidates?
PH2  "B3 + flow + gradual" (E1 without the PERSIST features): does PERSIST contribute anything inside E1?

Same learner, folds, thresholds, labels and statistics as r03; compared with r03's R0b runs.
"""
import sys
from pathlib import Path
import joblib, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r2lab import common, oofrun, paths, stats2, tables, candidates as C
from sbdlab import data
import e04_candidates_features_fusion as E4

PS = "X_ps_crop_seed11"
OUT = paths.cache_dir("r07")


def no_chain_table(T, vids, gt):
    """B3 candidates unchanged; PERSIST runs added only where no B3 candidate is within 2 frames."""
    out = {}
    fl = C.FLAGS + list(C.EXTRA_KINDS.values())
    added = 0
    for v in vids:
        b = T["B"][v]; n = b["n"]
        ps = tables.load_persist("crop_seed11", v)
        runs = C.detector_runs(ps["probs"], 0.5, 0.10, "ps")
        ab = b["ab"].copy(); flags = np.concatenate([b["X_flags"], np.zeros((len(ab), 3), np.float32)], 1)
        new = []
        for r in runs:
            near = np.where((ab[:, 0] - 0.5 <= r["b"] + 0.5 + 2) & (ab[:, 1] + 0.5 >= r["a"] - 0.5 - 2))[0] if len(ab) else []
            if len(near):
                flags[near, fl.index("in_" + r["kind"])] = 1
            else:
                new.append(r)
        # new PERSIST-only candidates are merged among themselves with the usual rule (they cannot touch B3's)
        mc = C.merge(new)
        nab = np.array([(r["a"], r["b"]) for r in mc], int).reshape(-1, 2)
        nfl = C.flags_table(mc, fl)
        added += len(nab)
        all_ab = np.concatenate([ab, nab]); order = np.lexsort((all_ab[:, 1], all_ab[:, 0]))
        all_ab = all_ab[order]; all_fl = np.concatenate([flags, nfl])[order]
        out[v] = dict(n=n, ab=all_ab, X_flags=all_fl, y_event=E4.event_aware(all_ab, gt[v]), new_ab=nab, order=order)
    return out, added


def main():
    common.check_frozen()
    vids = common.video_list(); gt = data.load_gt(); P = data.load_autoshot_probs(); groups = common.source_groups(vids)
    T = tables.build(); tables.add_persist(T, "crop_seed11")
    r0b = joblib.load(paths.CACHE2 / "r03" / "R0b.joblib")
    res = dict(note="POST HOC: written after seeing r03; exploratory only", arms={}, comparisons={})
    # PH1 table: features of B3 candidates come from T["B"]; features of new PERSIST-only candidates are computed here
    f = OUT / "PH1_table.joblib"
    if f.is_file():
        tab, added = joblib.load(f)
    else:
        from sbdlab import paths as p1
        sbdv, TR = p1.import_sbdv2(); eng = sbdv.Model(str(p1.SHIPPED_GENERIC_MODEL), lib=p1.sbdv2_lib())
        nc, added = no_chain_table(T, vids, gt); tab = {}
        loc_ix = None
        for v in vids:
            t = nc[v]; b = T["B"][v]; order = t["order"]; new_ab = t["new_ab"]
            fr = data.load_frames(v, mmap=False)
            if loc_ix is None:
                _, _, _, names = eng.features(fr, cuts=[(10, 11)], lenient=True); loc_ix = [names.index(x) for x in TR.FEATS_LOCAL]
            p = np.zeros(t["n"], np.float32); m = min(t["n"], len(P[v])); p[:m] = P[v][:m]
            ps = tables.load_persist("crop_seed11", v)
            blocks = {}
            for key, fn in (("X_cpp", lambda ab: tables._cpp(eng, loc_ix, fr, ab)), ("X_p", lambda ab: C.score_table(p, ab)),
                            ("X_ps", lambda ab: C.persist_table(ps, ab))):
                width = {"X_cpp": 30, "X_p": 6, "X_ps": 10}[key]
                Xb = b[PS if key == "X_ps" else key].reshape(-1, width)          # B3's own candidates, as in r03
                Xn = fn(new_ab).reshape(-1, width) if len(new_ab) else np.zeros((0, width), np.float32)
                blocks[key] = np.concatenate([Xb, Xn])[order]                      # same order as t["ab"]
            X = np.concatenate([blocks["X_cpp"], blocks["X_p"], t["X_flags"], blocks["X_ps"]], 1) if len(t["ab"]) else np.zeros((0, 1), np.float32)
            tab[v] = dict(n=t["n"], ab=t["ab"], y=t["y_event"], X=X)
        joblib.dump((tab, added), f)
    arms = {"PH1": tab, "PH2": tables.arm(T, "B", ["X_cpp", "X_p", "X_flags", "X_fl", "X_gr"])}
    runs = {}
    for a, tb in arms.items():
        g = OUT / f"{a}.joblib"
        if g.is_file():
            runs[a] = joblib.load(g)
        else:
            runs[a] = oofrun.run_arm(tb, vids, gt, groups); joblib.dump(runs[a], g)
        m = common.micro_row(stats2.pool(runs[a]["per"]))
        k = {x: sum(d[v][x] for d in runs[a]["kinds"] for v in vids) for x in ("hard_hits", "hard_n", "grad_hits", "grad_n")}
        m.update(recall_hard=k["hard_hits"] / k["hard_n"], recall_gradual=k["grad_hits"] / k["grad_n"])
        res["arms"][a] = m
        res["comparisons"][f"{a} vs R0b"] = common.compare(runs[a]["per"], r0b["per"], groups, runs[a]["kinds"], r0b["kinds"])
        c = res["comparisons"][f"{a} vs R0b"]
        print(a, m, f"dF1 {c['delta_f1']:+.4f} [{c['ci_low']:+.4f},{c['ci_high']:+.4f}] p {c['p_sign_flip']:.4f} reps+ {c['reps_positive']}"
              f" dGradR {c['d_grad_recall']:+.4f}", flush=True)
    res["PH1_persist_only_candidates_added"] = added
    res["PH1_candidates"] = int(sum(len(t["ab"]) for t in tab.values()))
    e1 = joblib.load(paths.CACHE2 / "r03" / "E1.joblib")
    res["comparisons"]["E1 vs PH2 (contribution of PERSIST features inside E1)"] = common.compare(e1["per"], runs["PH2"]["per"], groups, e1["kinds"], runs["PH2"]["kinds"])
    common.write_json("r07_posthoc.json", res)
    common.check_frozen()


if __name__ == "__main__":
    main()
