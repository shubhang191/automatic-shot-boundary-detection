"""How well two people agree on start and end, and how detectors compare with them.

Reads the answer files of the labelling pages (answers_<code>_page_<nn>.json) and key.json. Frame numbers are turned back into
video frames; a = last clean old frame, b = first clean new frame, exactly as in the official labels."""
import itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from se_data import MIN_GRADUAL, bin_name
from se_spans import cuts_of, overlaps


def read_answers(folder, key):
    """Table with one row per finished item and person. Unfinished items are counted, not guessed."""
    I = {i["id"]: i for i in key["items"]}; rows, seen, left = [], {}, 0
    for f in sorted(Path(folder).rglob("answers_*.json")):
        d = json.loads(f.read_text("utf-8"))
        if d.get("format") != "start-end-answers/1" or d.get("pack") != key["pack"]: raise ValueError(f"{f.name} does not belong to this pack")
        k = (d["annotator"], d["page"])
        if k in seen and seen[k][0] >= d["saved"]: continue             # the newest file of a page counts
        seen[k] = (d["saved"], d)
    for (who, _), (_, d) in seen.items():
        for x in d["items"]:
            i = I[x["id"]]
            if x["frames"] != i["hi"] - i["lo"] + 1: raise ValueError(f"{x['id']}: the clip length differs from the key")
            ok = x["type"] and (x["type"] == "none" or (x["s"] is not None and x["e"] is not None and x["e"] > x["s"]))
            if not ok: left += 1; continue
            t = x["type"] != "none"
            rows.append(dict(id=x["id"], who=who, type=x["type"], a=i["lo"] + x["s"] if t else np.nan, b=i["lo"] + x["e"] if t else np.nan, unsure=x["unsure"], seconds=x["seconds"],
                             ds=i["ds"], video=f"{i['ds']}/{i['v']}", kind=i["kind"], repeat_of=i["repeat_of"], ref_a=i["a"], ref_b=i["b"], length=i["b"] - i["a"] - 1))
    if not rows: raise FileNotFoundError(f"no finished items in {folder}")
    return pd.DataFrame(rows), left


def iou(x, y):
    """IoU of the frames a+1 ... b, the rule of the whole study (a hard cut is an empty interval: 1 if equal, else 0)."""
    (a, b), (c, d) = (x[0] + 1, x[1]), (y[0] + 1, y[1])
    if a == b and c == d: return float(a == c)
    u = max(b, d) - min(a, c); return max(0.0, min(b, d) - max(a, c)) / u if u > 0 else 0.0


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y); po = (x == y).mean(); pe = sum((x == c).mean() * (y == c).mean() for c in set(x) | set(y)); return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def boot(values, groups, reps=5000, seed=0):
    """Mean with a 95% interval from resampling whole videos."""
    d = pd.DataFrame(dict(v=np.asarray(values, float), g=list(groups))).groupby("g").v.agg(["sum", "size"]).to_numpy(float)
    if not len(d): return (np.nan,) * 3
    q = d[np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))].sum(1); lo, hi = np.percentile(q[:, 0] / q[:, 1], [2.5, 97.5]); return float(d[:, 0].sum() / d[:, 1].sum()), float(lo), float(hi)


def span_row(p, name):
    """p: rows with a, b (one source) and a2, b2 (the other) for the same items, both saying there is a transition."""
    j = [iou((r.a, r.b), (r.a2, r.b2)) for r in p.itertuples()]; m, lo, hi = boot(j, p.video); ds, de = (p.a - p.a2).abs(), (p.b - p.b2).abs()
    return dict(compared=name, items=len(p), mean_IoU=m, low=lo, high=hi, share_IoU50=np.mean(np.array(j) >= .5), start_diff_median=ds.median(), end_diff_median=de.median(), start_within_2=(ds <= 2).mean(), end_within_2=(de <= 2).mean(),
                start_within_5=(ds <= 5).mean(), end_within_5=(de <= 5).mean())


def pairs(T):
    """Two people on the same first-time items."""
    out, spans = [], []; F = T[T.repeat_of.isna()]
    for x, y in itertools.combinations(sorted(F.who.unique()), 2):
        p = F[F.who == x].merge(F[F.who == y][["id", "type", "a", "b"]], on="id", suffixes=("", "2"))
        if not len(p): continue
        yes, yes2 = p.type != "none", p.type2 != "none"; out.append(dict(people=f"{x} and {y}", items=len(p), same_yes_no=(yes == yes2).mean(), kappa_yes_no=kappa(yes, yes2), same_type=(p.type == p.type2).mean(), kappa_type=kappa(p.type, p.type2)))
        g = p[yes & yes2 & (p.length >= MIN_GRADUAL)]; spans.append(span_row(g, f"{x} and {y}, all graduals"))
        spans += [span_row(q, f"{x} and {y}, {d.upper()}") for d, q in g.groupby("ds")]
        spans += [span_row(g[g.length.map(bin_name) == b], f"{x} and {y}, {b} frames") for b in sorted(set(g.length.map(bin_name)), key=lambda b: int(b.split('-')[0].rstrip('+')))]
    return pd.DataFrame(out), pd.DataFrame(spans)


def repeats(T):
    """The same person on the same moment twice, shown with a different window."""
    r = T[T.repeat_of.notna()]; p = r.merge(T[["id", "who", "type", "a", "b"]], left_on=["repeat_of", "who"], right_on=["id", "who"], suffixes=("", "2")); q = p[(p.type != "none") & (p.type2 != "none")]
    return pd.DataFrame([dict(span_row(g, f"{w} with {w} later"), same_yes_no=((p[p.who == w].type != "none") == (p[p.who == w].type2 != "none")).mean()) for w, g in q.groupby("who") if len(g)])


def nearest(r, scenes):
    c = [x for x in cuts_of(scenes) if overlaps((r.a, r.b), x)]; return min(c, key=lambda x: abs(x[0] - r.a) + abs(x[1] - r.b)) if c else None


def against(T, sources):
    """Every source of spans (official labels, TransVLM labels, detectors) against each person, on official graduals where
    the person marks a transition. ``found`` is the share of these the source has at all; IoU counts the others as 0."""
    F = T[T.repeat_of.isna() & (T.type != "none") & (T.kind == "official_gradual")]; rows = []
    for name, sc in sources.items():
        for who, g in F.groupby("who"):
            m = [nearest(r, sc[r.ds][r.video.split("/")[1]]) for r in g.itertuples()]; j = [iou((r.a, r.b), x) if x else 0.0 for r, x in zip(g.itertuples(), m)]; k = [q for q, x in zip(j, m) if x]; mean, lo, hi = boot(j, g.video)
            rows.append(dict(source=name, person=who, items=len(g), found=np.mean([x is not None for x in m]), mean_IoU=mean, low=lo, high=hi, IoU_if_found=np.mean(k) if k else np.nan))
    return pd.DataFrame(rows)


def verdicts(T):
    """Share of items of each kind where a person sees a transition, and the types they chose."""
    F = T[T.repeat_of.isna()]; d = F.groupby(["kind", "who"]).agg(items=("id", "size"), says_transition=("type", lambda x: (x != "none").mean()), unsure=("unsure", "mean"), median_seconds=("seconds", "median"))
    return d.join(F.groupby(["kind", "who"]).type.value_counts(normalize=True).unstack(fill_value=0).round(2))
