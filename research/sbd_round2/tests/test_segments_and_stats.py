"""Segment-level evaluation and the paired statistics."""
import numpy as np
import pytest
from r2lab import segments as S, stats2
from sbdlab import scoring


def _scenes(cuts, n):
    return scoring.scenes_from_cuts(cuts, n)


def test_match_pairs_agrees_with_the_official_counts():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = 400
        g = sorted({int(x) for x in rng.integers(5, 390, 12)}); p = sorted({int(x) for x in rng.integers(5, 390, 12)})
        G = _scenes([(a, a + int(rng.integers(1, 4))) for a in g], n); P = _scenes([(a, a + 1) for a in p], n)
        tp = len(S.match_pairs(G, P))
        assert tp == scoring.count(G, P)[0]


def test_interval_iou_and_event_table():
    assert S.interval_iou((10, 11), (10, 11)) == 1.0          # identical hard cuts
    assert S.interval_iou((10, 11), (11, 12)) == 0.0
    assert S.interval_iou((10, 20), (10, 20)) == 1.0
    assert S.interval_iou((10, 20), (15, 20)) == pytest.approx(4 / 9)
    assert S.interval_iou((10, 20), (14, 15)) == 0.0          # a point prediction has no overlap with a span
    G = _scenes([(50, 51), (100, 110)], 300); P = _scenes([(51, 52), (104, 108)], 300)
    rows = S.event_table(G, P)
    assert [r["hit"] for r in rows] == [1, 1] and rows[1]["kind"] == "gradual"
    assert rows[1]["start_err"] == 4 and rows[1]["end_err"] == 2
    s = S.summarise_events(rows)
    assert s["recall_gradual"] == 1.0 and s["grad_iou_mean"] == pytest.approx(3 / 9)


def test_time_segments_round_trip_and_transvlm_perfect_score():
    pytest.importorskip("transvlm_eval")
    G = {"v": _scenes([(50, 51), (100, 110), (200, 201)], 300)}
    segs = S.time_segments(G["v"], 25.0)
    assert segs[0] == dict(start_time=51 / 25, end_time=51 / 25) and segs[1]["end_time"] == pytest.approx(110 / 25)
    assert np.array_equal(S.frames_from_time_segments(segs, 25.0, 300), G["v"])
    per_tol, ttmean = S.transvlm(G, G, {"v": 25.0}, {"v": 300})
    assert ttmean["cl_f1"] == pytest.approx(1.0) and per_tol[0.0]["cl_tp"] == 3


def test_sign_flip_and_bootstrap_on_identical_and_shifted_arms():
    rng = np.random.default_rng(3)
    per = {f"v{i}": np.array([rng.integers(5, 20), rng.integers(0, 5), rng.integers(0, 5)]) for i in range(60)}
    groups = {v: v for v in per}
    assert stats2.sign_flip(per, per, groups, n=2000)["p"] == 1.0
    better = {v: c + np.array([2, -min(c[1], 1), -min(c[2], 1)]) for v, c in per.items()}
    t = stats2.sign_flip(better, per, groups, n=2000)
    assert t["delta_f1"] > 0 and t["p"] < 0.01
    b = stats2.bootstrap(better, per, groups, n=1000)
    assert b["ci_low"] > 0


def test_holm_and_pool():
    adj = stats2.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    p = stats2.pool([{"v": np.array([1, 2, 3])}, {"v": np.array([2, 0, 1])}])
    assert p["v"].tolist() == [3, 2, 4]


def test_candidate_level_prefers_the_better_probabilities():
    rng = np.random.default_rng(4); y = rng.integers(0, 2, 400)
    good = np.clip(y * 0.7 + 0.15 + rng.normal(0, 0.1, 400), 0.01, 0.99); bad = np.full(400, 0.5)
    r = stats2.candidate_level(y, good, bad, np.arange(400) // 4, n=500)
    assert r["d_logloss"] < 0 and r["d_logloss_hi"] < 0 and r["d_auc"] > 0
