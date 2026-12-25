"""Metrics and exports. The study's own scorers are reused unchanged: sbdlab.scoring (official 2-frame point scorer),
sbdlab.stats / r2lab.stats2 (paired bootstrap), r2lab.segments (localisation) and TransVLM's transvlm_eval."""
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import xd_env
import xd_labels as LB
from r2lab import segments, stats2
from sbdlab import scoring, stats
from xd_methods import CONFIGS, FAMILY, NAMES, RAW


def per_video(gt, preds):
    """{config: {video: [TP, FP, FN]}}"""
    return {c: {v: scoring.count(gt[v], p[v]) for v in gt} for c, p in preds.items()}


def events(gt, pred):
    rows = []
    for v in gt:
        for r in segments.event_table(gt[v], pred[v]):
            rows.append(dict(r, video=v))
    return rows


def point_table(gt, preds):
    """One row per configuration: micro TP, FP, FN, P, R, F1, macro F1, and recall of hard and gradual transitions."""
    out = []
    for c, _, fam in CONFIGS:
        per = {v: scoring.count(gt[v], preds[c][v]) for v in gt}; m = stats2.micro(per); df = pd.DataFrame(events(gt, preds[c]))
        rec = lambda k: float(df[df.kind == k].hit.mean()) if (df.kind == k).any() else np.nan
        out.append(dict(config=c, method=NAMES[c], family=fam, videos=len(gt), **m, macro_F1=float(np.mean([scoring.f1(x) for x in per.values()])),
                        hard_recall=rec("hard"), gradual_recall=rec("gradual"), n_hard=int((df.kind == "hard").sum()), n_gradual=int((df.kind == "gradual").sum())))
    return pd.DataFrame(out)


def exact_sign_flip(per_a, per_b):
    """Two-sided paired randomisation test of the micro F1 difference with videos as units: all 2^N swaps when N <= 14,
    else r2lab.stats2.sign_flip. With N videos the smallest possible p is 2 / 2^N."""
    vids = sorted(per_a); N = len(vids)
    if N > 14:
        r = stats2.sign_flip(per_a, per_b, {v: v for v in vids}); return dict(p=r["p"], p_min=2 / 2 ** N, exact=False)
    A = np.array([per_a[v] for v in vids], float); B = np.array([per_b[v] for v in vids], float)
    s = np.array(list(itertools.product((0, 1), repeat=N)), float)[..., None]
    f = lambda S: 2 * S[:, 0] / np.maximum(2 * S[:, 0] + S[:, 1] + S[:, 2], 1)
    d = f((s * A + (1 - s) * B).sum(1)) - f(((1 - s) * A + s * B).sum(1))
    obs = scoring.f1(A.sum(0)) - scoring.f1(B.sum(0))
    return dict(p=float(np.mean(np.abs(d) >= abs(obs) - 1e-12)), p_min=2 / 2 ** N, exact=True)


def paired_table(gt, preds):
    """Every configuration against its own detector's Raw output, and B3 + X6 against B3."""
    per = per_video(gt, preds); rows = []
    pairs = [(c, RAW[f]) for c, _, f in CONFIGS if c != RAW[f]] + [("06_autoshot_b3_x6", "05_autoshot_b3")]
    for a, b in pairs:
        bs = stats.paired_bootstrap(per[a], per[b]); sf = exact_sign_flip(per[a], per[b])
        d = np.array([scoring.f1(per[a][v]) - scoring.f1(per[b][v]) for v in gt])
        rows.append(dict(config=a, method=NAMES[a], reference=NAMES[b], videos=len(gt), delta_F1=bs["delta_f1"], ci_low=bs["ci_low"], ci_high=bs["ci_high"],
                         p_sign_flip=sf["p"], smallest_possible_p=sf["p_min"], exact_test=sf["exact"], videos_better=int((d > 1e-12).sum()),
                         videos_equal=int((np.abs(d) <= 1e-12).sum()), videos_worse=int((d < -1e-12).sum()),
                         mean_video_delta=float(d.mean())))
    main = {i: r["p_sign_flip"] for i, r in enumerate(rows[:-1])}
    for i, p in stats2.holm(main).items():
        rows[i]["p_holm_vs_raw"] = p
    return pd.DataFrame(rows)


def localisation_table(gt, preds):
    """Localisation of matched gradual transitions; frame interval [a+1, b] as in r2lab.segments."""
    rows = []
    for c, _, _ in CONFIGS:
        ev = events(gt, preds[c]); m = segments.summarise_events(ev)
        name = {"05_autoshot_b3": "B3 (native spans)", "06_autoshot_b3_x6": "B3 + X6 (learned spans)"}.get(c, NAMES[c])
        rows.append(dict(config=c, method=name, gradual_events=m["n_gradual"], gradual_matched=sum(r["hit"] for r in ev if r["kind"] == "gradual"),
                         **{k: m.get(k, np.nan) for k in ("grad_iou_mean", "grad_iou_ge_05", "grad_start_err_median", "grad_end_err_median",
                                                          "grad_start_err_mean", "grad_end_err_mean", "grad_pred_point_share")}))
    return pd.DataFrame(rows)


def x6_effect(gt, preds, n=5000):
    """Paired video bootstrap of B3 + X6 minus B3 for the localisation of matched gradual transitions (mean IoU, share
    with IoU >= 0.5, mean of the start and end errors), the same statistics as r04.loc_ci. Resamples in which one
    method has no matched gradual transition are skipped."""
    def agg(c):
        M = {v: np.zeros(4) for v in gt}
        for r in events(gt, preds[c]):
            if r["kind"] == "gradual" and r["hit"]:
                M[r["video"]] += (r["iou"], r["iou"] >= 0.5, (r["start_err"] + r["end_err"]) / 2, 1)
        return np.array([M[v] for v in sorted(gt)])
    A, B = agg("06_autoshot_b3_x6"), agg("05_autoshot_b3")
    if not (A[:, 3].sum() and B[:, 3].sum()):
        return pd.DataFrame()
    f = lambda M: M[..., :3] / M[..., 3:]
    idx = np.random.default_rng(stats2.BOOT_SEED).integers(0, len(A), (n, len(A))); a, b = A[idx].sum(1), B[idx].sum(1)
    ok = (a[:, 3] > 0) & (b[:, 3] > 0); lo, hi = np.percentile(f(a[ok]) - f(b[ok]), [2.5, 97.5], axis=0)
    fa, fb = f(A.sum(0)), f(B.sum(0))
    return pd.DataFrame([dict(statistic=k, B3_X6=fa[i], B3=fb[i], delta=fa[i] - fb[i], ci_low=lo[i], ci_high=hi[i])
                         for i, k in enumerate(("mean IoU", "share IoU >= 0.5", "mean boundary error (frames)"))])


def transvlm_table(gt, tv_segs, tv_videos, preds):
    """transvlm_eval (unchanged, 11 tolerances and their mean) against the official labels converted to segments and
    against TransVLM's own labels, both in TransVLM's convention ([a/fps, b/fps]). The *_r2 columns repeat the official
    labels with the zero-length hard cuts of r2lab.segments, so they compare with the Round 2 SHOT200 table. Also the
    2-frame point scorer against TransVLM's labels."""
    from transvlm_eval.pipeline import score
    vids = list(gt); dur = {v: float(tv_videos[v]["duration"]) for v in vids}; fps = {v: LB.FPS for v in vids}
    n = {v: int(tv_videos[v]["num_frames"]) for v in vids}
    off = {v: LB.time_segments(gt[v]) for v in vids}; own = {v: tv_segs[v] for v in vids}
    own_sc = {v: LB.scenes_from_transvlm(tv_segs[v], n[v])[0] for v in vids}
    keep = (("cl_f1", "cl_f1"), ("tl_f1", "tl_f1"), ("abe_mabe", "mabe_s"))
    rows = []
    for c, _, _ in CONFIGS:
        r = dict(config=c, method=NAMES[c]); pr = {v: LB.time_segments(preds[c][v]) for v in vids}
        for name, G in (("official", off), ("transvlm", own)):
            tt = score(G, pr, dur)[1]; r.update({f"{name}_ttmean_{b}": tt[a] for a, b in keep})
        # durations in the Round 2 convention: frame count / fps
        tt = segments.transvlm({v: gt[v] for v in vids}, {v: preds[c][v] for v in vids}, fps, n)[1]
        r.update({f"official_r2_ttmean_{b}": tt[a] for a, b in keep})
        m = stats2.micro({v: scoring.count(own_sc[v], preds[c][v]) for v in vids})
        r.update({f"transvlm_point_{k}": m[k] for k in ("TP", "FP", "FN", "P", "R", "F1")}); rows.append(r)
    return pd.DataFrame(rows)


def runtime_table(stages, frames):
    """stages: [(stage name, {video: Stage result})]; frames: {video: frame count}. ms per 1,000 frames and peak memory."""
    rows = []
    for name, per in stages:
        vs = [v for v in per if per[v]]
        if not vs:
            continue
        sec = sum(per[v]["seconds"] for v in vs); nf = sum(frames[v] for v in vs); gpu = [per[v]["gpu_peak_mb"] for v in vs if per[v].get("gpu_peak_mb") is not None]
        rows.append(dict(stage=name, videos=len(vs), frames=nf, seconds=sec, ms_per_1000_frames=1e6 * sec / nf,
                         rss_peak_mb=max(per[v]["rss_peak_mb"] for v in vs), rss_added_mb=max(per[v]["rss_peak_mb"] - per[v]["rss_start_mb"] for v in vs),
                         gpu_peak_mb=max(gpu) if gpu else np.nan, peak_was_reset=all(per[v]["peak_was_reset"] for v in vs)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- exports
def _tex(x):
    for a, b in (("\\", r"\textbackslash "), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        x = x.replace(a, b)
    return x.replace("<=", r"$\le$").replace(">=", r"$\ge$").replace("+", r"$+$")


def latex(df, cols, caption, label):
    """A plain booktabs table. cols: [(column, header, format or None)]."""
    body = []
    for _, r in df.iterrows():
        cells = []
        for c, _, f in cols:
            x = r[c]
            cells.append("--" if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else _tex(str(x)) if f is None else format(x, f))
        body.append(" & ".join(cells) + r" \\")
    align = "".join("l" if f is None else "r" for _, _, f in cols)
    return "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
                      " & ".join(_tex(h) for _, h, _ in cols) + r" \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


LATEX = {
    "point": [("method", "Method", None), ("TP", "TP", "d"), ("FP", "FP", "d"), ("FN", "FN", "d"), ("P", "P", ".4f"), ("R", "R", ".4f"), ("F1", "F1", ".4f"),
              ("hard_recall", "Hard R", ".4f"), ("gradual_recall", "Grad. R", ".4f")],
    "paired": [("method", "Method", None), ("reference", "Reference", None), ("delta_F1", "Delta F1", "+.4f"), ("ci_low", "CI low", "+.4f"),
               ("ci_high", "CI high", "+.4f"), ("p_sign_flip", "p", ".4f"), ("p_holm_vs_raw", "p (Holm)", ".4f")],
    "localisation": [("method", "Method", None), ("gradual_matched", "Matched", "d"), ("grad_iou_mean", "IoU", ".3f"), ("grad_iou_ge_05", "IoU >= 0.5", ".3f"),
                     ("grad_start_err_median", "Start med.", ".1f"), ("grad_start_err_mean", "Start mean", ".2f"), ("grad_end_err_median", "End med.", ".1f"),
                     ("grad_end_err_mean", "End mean", ".2f"), ("grad_pred_point_share", "Point share", ".3f")],
    "x6_effect": [("statistic", "Statistic", None), ("B3", "B3", ".3f"), ("B3_X6", "B3 + X6", ".3f"), ("delta", "Delta", "+.3f"), ("ci_low", "CI low", "+.3f"), ("ci_high", "CI high", "+.3f")],
    "transvlm": [("method", "Method", None)] + [(f"{g}_ttmean_{m}", f"{h} {t}", ".4f") for g, h in (("official", "Off."), ("transvlm", "TV"))
                                               for m, t in (("cl_f1", "case F1"), ("tl_f1", "time F1"), ("mabe_s", "mABE (s)"))],
    "runtime": [("stage", "Stage", None), ("ms_per_1000_frames", "ms / 1k frames", ".1f"), ("rss_peak_mb", "Peak RAM (MB)", ".0f"),
                ("rss_added_mb", "Added RAM (MB)", ".0f"), ("gpu_peak_mb", "GPU (MB)", ".0f")],
}


def export(tables, out, prefix, title, notes):
    """CSV and LaTeX per table and one JSON with all tables and the notes."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); files = []
    for k, df in tables.items():
        if df is None or not len(df):
            continue
        p = out / f"{prefix}_{k}.csv"; df.to_csv(p, index=False); files.append(p)
        if k in LATEX:
            t = out / f"{prefix}_{k}.tex"; t.write_text(latex(df, LATEX[k], f"{_tex(title)}: {k.replace('_', ' ')}.", f"tab:{prefix}_{k}")); files.append(t)
    files.append(xd_env.write_json(out / f"{prefix}_results.json", dict(title=title, notes=notes, tables={k: df.to_dict("records") for k, df in tables.items() if df is not None})))
    return files
