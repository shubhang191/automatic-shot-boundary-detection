"""Which moments people should look at: the error sheets and the labelling pack. Every choice is random with a fixed seed
and uses labels and saved detector outputs only, never a new model of this study."""
import hashlib
import numpy as np
from se_data import AUTOSHOT, MIN_GRADUAL, OMNI, S, TINY, bin_name
from se_spans import cuts_of, overlaps

BBC_EPISODES = (1, 2, 8, 10, 11)         # the five episodes with the most graduals of 6+ frames (76 of 98)
DETECTORS = (AUTOSHOT, OMNI, TINY)


def false_cuts(gt, scenes): return [c for c, ok in zip(cuts_of(scenes), S.match(gt, scenes)[0]) if not ok]


def missed(gt, scenes): return [i for i, ok in enumerate(S.match(gt, scenes)[1]) if not ok]


def shared_false(ds, v):
    """False cuts of AutoShot that OmniShotCut and TinyCut also make, with OmniShotCut's own span."""
    F = {d: false_cuts(ds.gt[v], ds.pred[v][d]) for d in DETECTORS}; out = []
    for x in F[AUTOSHOT]:
        o = [c for c in F[OMNI] if overlaps(x, c)]
        if o and any(overlaps(x, c) for c in F[TINY]): out.append(min(o, key=lambda c: abs(c[0] + c[1] - x[0] - x[1])))
    return sorted(set(out))


def error_groups(rai, bbc, seed=0):
    """{group: [dict(ds, v, a, b, note)]} for the contact sheets."""
    rng = np.random.default_rng(seed); G = {k: [] for k in ("A_rai_cuts_that_all_three_detectors_get_wrong", "B_bbc_cuts_that_all_three_detectors_get_wrong", "C_long_transitions_that_all_three_miss",
                                                            "D_bbc_episode_8_missed_by_autoshot_only", "E_official_and_transvlm_labels_differ_most")}; dis = []
    for ds, key in ((rai, "A_rai_cuts_that_all_three_detectors_get_wrong"), (bbc, "B_bbc_cuts_that_all_three_detectors_get_wrong")):
        for v in ds.vids:
            tv, gt = cuts_of(ds.tv[v]), cuts_of(ds.gt[v])
            G[key] += [dict(ds=ds.name, v=v, a=a, b=b, note="in TransVLM labels" if any(overlaps((a, b), t) for t in tv) else "not in TransVLM labels") for a, b in shared_false(ds, v)]
            miss = [set(missed(ds.gt[v], ds.pred[v][d])) for d in DETECTORS]
            G["C_long_transitions_that_all_three_miss"] += [dict(ds=ds.name, v=v, a=gt[i][0], b=gt[i][1], note=f"official, {gt[i][1] - gt[i][0] - 1} frames") for i in sorted(set.intersection(*miss)) if gt[i][1] - gt[i][0] - 1 > 30]
            if v == "bbc_08":
                k = sorted(miss[0] - miss[1]); k = sorted(rng.choice(k, min(36, len(k)), replace=False)) if k else []
                G["D_bbc_episode_8_missed_by_autoshot_only"] += [dict(ds=ds.name, v=v, a=gt[i][0], b=gt[i][1], note="official, OmniShotCut finds it") for i in k]
            for a, b in gt:
                o = [t for t in tv if overlaps((a, b), t)]
                if b - a - 1 >= MIN_GRADUAL and o:
                    t = min(o, key=lambda t: abs(t[0] - a) + abs(t[1] - b)); dis.append((abs(t[0] - a) + abs(t[1] - b), dict(ds=ds.name, v=v, a=min(a, t[0]), b=max(b, t[1]), marks=[(a, b), t], note=f"official {a}-{b}, TransVLM {t[0]}-{t[1]}")))
    G["E_official_and_transvlm_labels_differ_most"] = [d for _, d in sorted(dis, key=lambda x: -x[0])[:24]]
    return G


def item_id(*k): return hashlib.sha256("|".join(map(str, k)).encode()).hexdigest()[:10]


def pack_items(rai, bbc, seed=2027, n_gradual=60, n_false=(20, 8), n_tv=(8, 8), n_hard=(10, 10), n_repeat=18):
    """The labelling pack: a list of dicts with id, ds, v, a, b (reference span), kind, window [lo, hi], first shown frame and
    ``repeat_of``. Order is random; repeats come in the second half. Only id, frames and first frame reach the page."""
    rng = np.random.default_rng(seed); items = []
    for q, ds in enumerate((rai, bbc)):
        cells = {}
        for v in ds.vids:
            for a, b in cuts_of(ds.gt[v]):
                if b - a - 1 >= MIN_GRADUAL: cells.setdefault((bin_name(b - a - 1), v), []).append((a, b))
        for c in cells.values(): rng.shuffle(c)
        bins = sorted({b for b, _ in cells}, key=lambda b: int(b.split("-")[0].rstrip("+"))); got = []
        while len(got) < n_gradual and any(cells.values()):              # round robin over length bins, then over videos
            for b in bins:
                k = [c for c in cells if c[0] == b and cells[c]]
                if k and len(got) < n_gradual:
                    used = {c: sum(g[0] == c[1] for g in got) for c in k}; c = min(k, key=lambda c: (used[c], rng.random())); got.append((c[1], *map(int, cells[c].pop())))
        items += [dict(ds=ds.name, v=v, a=a, b=b, kind="official_gradual") for v, a, b in got]
        f = [(v, a, b) for v in ds.vids for a, b in shared_false(ds, v)]
        only = [(v, a, b) for v in ds.vids for a, b in cuts_of(ds.tv[v]) if b - a - 1 >= MIN_GRADUAL and not any(overlaps((a, b), g) for g in cuts_of(ds.gt[v]))]
        hard = [(v, a, b) for v in ds.vids for a, b in cuts_of(ds.gt[v]) if b == a + 1]
        for pool, k, kind in ((f, n_false[q], "false_cut_of_all_detectors"), (only, n_tv[q], "only_in_transvlm_labels"), (hard, n_hard[q], "official_hard_cut")):
            for i in rng.permutation(len(pool))[:k]: items.append(dict(ds=ds.name, v=pool[i][0], a=int(pool[i][1]), b=int(pool[i][2]), kind=kind))
    D = {"rai": rai, "bbc": bbc}; items = [items[i] for i in rng.permutation(len(items))]
    for i in items: window(i, D[i["ds"]], rng); i["id"], i["repeat_of"] = item_id(seed, i["ds"], i["v"], i["a"], i["b"], 0), None
    half = len(items) // 2; src = [i for i in items[:half] if i["kind"] == "official_gradual"]; rep = []
    for j in rng.permutation(len(src))[:n_repeat]:
        i = dict(src[j]); window(i, D[i["ds"]], rng); i["id"], i["repeat_of"] = item_id(seed, i["ds"], i["v"], i["a"], i["b"], 1), src[j]["id"]; rep.append(i)
    tail = items[half:] + rep; return items[:half] + [tail[i] for i in rng.permutation(len(tail))]


def window(i, ds, rng):
    """Random context of 15 to 60 frames on both sides, cut at neighbouring official transitions, and a random first frame
    inside the reference span, so that neither the window nor the opening picture gives the ends away."""
    a, b, v = i["a"], i["b"], i["v"]; nb = [c for c in cuts_of(ds.gt[v]) if c != (a, b)]
    lo = max([c[1] for c in nb if c[1] <= a] + [0]); hi = min([c[0] for c in nb if c[0] >= b] + [ds.n(v) - 1])
    i["lo"], i["hi"] = max(lo, a - int(rng.integers(15, 61))), min(hi, b + int(rng.integers(15, 61))); i["first"] = int(rng.integers(a, b + 1))
