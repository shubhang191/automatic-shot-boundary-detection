import numpy as np
import pytest
import se_colab as SC, se_data as D, se_metrics as M, se_spans as P
from conftest import fake_dataset, synthetic_video


def test_respan_keeps_every_cut_and_never_crosses_a_neighbour():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(30, 200)); pts = np.sort(rng.choice(np.arange(1, n - 1), 2 * int(rng.integers(1, 6)), replace=False)); cuts = [(int(a), int(b)) for a, b in pts.reshape(-1, 2)]
        new = [(a - int(rng.integers(-5, 60)), b + int(rng.integers(-5, 60))) for a, b in cuts]; s = P.respan(cuts, new, n)
        assert len(s) == len(cuts) + 1 and s[0, 0] == 0 and s[-1, 1] == n - 1 and (s[:, 1] >= s[:, 0]).all() and (s[1:, 0] > s[:-1, 1]).all()
    assert P.cuts_of(P.respan([(10, 11), (40, 45)], [(5, 20), (38, 50)], 100)) == [(5, 20), (38, 50)]
    assert P.cuts_of(P.respan([(10, 11), (20, 21)], [(5, 30), (2, 30)], 100)) == [(5, 15), (15, 30)] and len(P.respan([], [], 9)) == 1


def test_many_hot_run_uses_the_label_rule_of_autoshot():
    """AutoShot marks frames a ... b-1 of a transition (a hard cut marks frame a only)."""
    m = np.zeros(60); m[20:30] = 1; assert P.run_span([(24, 25)], m, .5) == [(20, 30)]
    m[:] = 0; m[24] = 1; assert P.run_span([(24, 25)], m, .5) == [(24, 25)] and P.run_span([(40, 41)], m, .5) == [(40, 41)]


def test_ramp_fit_recovers_known_dissolves():
    rng = np.random.default_rng(0); t = np.arange(80)
    for a, b in ((10, 11), (10, 40), (3, 70), (30, 33)): assert max(abs(np.subtract(P.fit_ramp(np.clip((t - a) / (b - a), 0, 1) + rng.normal(0, .01, 80))[:2], (a, b)))) <= 1
    old, new = rng.integers(0, 255, (2, 27, 48, 3)).astype(float); f = np.stack([(1 - w) * old + w * new for w in np.clip((np.arange(400) - 150) / 90, 0, 1)]).astype(np.uint8)
    s, e, g = P.ramp_fits(f, [(190, 191)], 400)[0]; assert abs(s - 150) <= 2 and abs(e - 240) <= 2 and g > 100
    x = np.clip(np.concatenate([np.repeat(old[None], 50, 0), np.repeat(new[None], 50, 0)]) + rng.normal(0, 4, (100, 27, 48, 3)), 0, 255).astype(np.uint8); fit = P.ramp_fits(x, [(49, 50)], 100)
    assert fit[0][2] < 1.3 and P.ramp_span([(49, 50)], fit, 2) == [(49, 50)] and P.ramp_span([(190, 191)], [(s, e, g)], 2) == [(s, e)]


def test_main_number_counts_missed_transitions_as_zero(ds):
    gt = ds.gt; full = M.summary(gt, gt); assert full["IoU_all"] == full["IoU_found"] == full["F1"] == full["hard_kept_sharp"] == 1
    none = {v: np.array([[0, ds.n(v) - 1]]) for v in gt}; s = M.summary(gt, none); assert s["IoU_all"] == 0 and np.isnan(s["IoU_found"])
    d = M.bootstrap_diff(gt, gt, none); assert d["diff"] == d["low"] == d["high"] == 1 and d["units"] == 3
    b = M.by_length(gt, {"x": gt}); assert (b.x == 1).all() and b.events.sum() == sum(b - a > 1 for v in gt for a, b in P.cuts_of(gt[v]))
    wide = {v: P.respan(P.cuts_of(s), [(a - 5, b + 5) for a, b in P.cuts_of(s)], ds.n(v)) for v, s in gt.items()}
    assert M.balanced(M.events(gt, wide)) < M.balanced(M.events(gt, gt)) == 1


def test_every_simple_method_keeps_the_decisions(ds):
    H = {"shot200": {v: np.clip(p * 1.05, 0, 1) for v, p in ds.probs.items()}, "rai": None}; rai = fake_dataset("rai", seed=9); H["rai"] = rai.probs
    D2 = {"shot200": fake_dataset("shot200", k=6), "rai": rai}; H["shot200"] = D2["shot200"].probs; R, info = SC.span_methods(D2, H)
    for n, d in D2.items():
        for m, s in R[n].items():
            base = D.AUTOSHOT if m.startswith("AutoShot,") else D.OMNI if m.startswith("OmniShotCut") else None
            if base: assert all(len(s[v]) == len(d.pred[v][base]) for v in d.vids), m
    gt = {v: rai.gt[v] for v in rai.vids}; q = {m: M.summary(gt, s)["IoU_all"] for m, s in R["rai"].items()}; assert q["AutoShot, OmniShotCut span (fusion)"] > q["AutoShot own span"] + .3
    best, scores = SC.strongest_simple(D2, R); assert scores[best] == max(scores.values()) and len(info["many"]["fold_settings"]) == 5


def test_go_rule():
    ok = dict(low=.01, F1=.95, F1_ref=.951, hard_kept_sharp=.97); assert SC.decision(dict(rai=ok, bbc=ok)) == ("GO", [])
    for bad in (dict(low=0.0), dict(F1=.94), dict(hard_kept_sharp=.9)): assert SC.decision(dict(rai=ok, bbc={**ok, **bad}))[0] == "NO-GO"


def test_scenes_survive_saving(ds, tmp_path):
    f = tmp_path / "x.json"; D.save_scenes(f, {"gt": ds.gt}); r = D.load_scenes(f)["gt"]; assert all(np.array_equal(r[v], ds.gt[v]) for v in ds.gt)
