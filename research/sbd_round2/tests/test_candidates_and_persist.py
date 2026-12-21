"""The Round 2 candidate code must agree with the round-1 B3 code it extends, and the PERSIST decoders with PERSIST's own."""
import numpy as np
import pytest
from r2lab import candidates as C, persist_scores as PS
from sbdlab import rescue_verifier as RV, scoring


def test_run_pairs_matches_the_legacy_rule():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.random(int(rng.integers(1, 60))).astype(np.float32)
        b = p > 0.5; want = []; i = 0
        while i < len(b):                                   # sbd_verifier.run_pairs, verbatim logic
            if b[i]:
                j = i
                while j + 1 < len(b) and b[j + 1]:
                    j += 1
                want.append((i, j)); i = j + 1
            else:
                i += 1
        assert C.run_pairs(p, 0.5) == want


def _random_cands(rng, kinds):
    out = []
    for _ in range(int(rng.integers(0, 25))):
        a = int(rng.integers(1, 300)); b = a + int(rng.integers(1, 6)); k = kinds[int(rng.integers(0, len(kinds)))]
        r = dict(a=a, b=b, kind=k, rank={"as_base": 0, "omni": 1, "as_low": 2, "rescue": 3}[k])
        if k == "omni":
            r.update(lab_hard_cut=int(rng.integers(0, 2)), lab_sudden_jump=int(rng.integers(0, 2)), lab_transition=0,
                     lab_new_start=int(rng.integers(0, 2)), n_dropped=int(rng.integers(0, 3)))
        out.append(r)
    return out


def test_merge_reproduces_round1_merge_on_b3_kinds():
    rng = np.random.default_rng(1)
    for _ in range(300):
        cl = _random_cands(rng, ["as_base", "as_low", "rescue", "omni"])
        old, new = RV.merge([dict(r) for r in cl]), C.merge([dict(r) for r in cl])
        assert len(old) == len(new)
        for o, n in zip(old, new):
            assert {k: n[k] for k in o} == o
            assert n["in_ps_base"] == n["in_ps_low"] == n["in_grad"] == 0


def test_detector_runs_and_persist_features():
    p = np.zeros(100, np.float32); p[20:23] = 0.8; p[50:52] = 0.2; p[80] = 0.4
    runs = C.detector_runs(p, 0.5, 0.10, "ps")
    assert [(r["a"], r["b"], r["kind"]) for r in runs] == [(20, 23, "ps_base"), (50, 52, "ps_low"), (80, 81, "ps_low")]
    ps = dict(probs=p, change=np.full(100, 0.1, np.float32), transient=np.linspace(0, 1, 100).astype(np.float32),
              **{"return": np.zeros(100, np.float32)}, joint=np.ones(100, np.float32))
    f = C.persist_feats(ps, 20, 23)
    assert f[:6] == RV.p_feats(p, 20, 23)
    assert f[6] == pytest.approx(0.1) and f[7] == pytest.approx(ps["transient"][20]) and f[9] == 1.0


def test_paper_mask_matches_the_documented_coverage():
    m = PS.paper_mask(128)          # docs/USAGE.md: "--edges paper scores frames 24-103 of a 128-frame video"
    assert np.flatnonzero(m).tolist() == list(range(24, 104))
    assert not PS.paper_mask(63).any()


def test_paper_scenes_match_persists_metric_code():
    metric = pytest.importorskip("persist_sbd.train.metric")
    rng = np.random.default_rng(2)
    for _ in range(200):
        n = int(rng.integers(64, 200)); p = (rng.random(n) > 0.85).astype(np.float32)
        want = metric.predictions_to_scenes(((p >= 0.5) & PS.paper_mask(n)).astype(np.int8))
        assert np.array_equal(PS.paper_scenes(p, 0.5), want)


def test_paper_scenes_follow_the_official_autoshot_convention():
    p = np.zeros(200, np.float32); p[100:103] = 0.9
    sc = PS.paper_scenes(p, 0.5)
    assert np.array_equal(sc, scoring.official_autoshot_scenes(p, 0.5))
