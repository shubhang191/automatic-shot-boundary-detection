"""Properties of the experimental AutoShot decoders (E05) and of the candidate merging used for fusion (E04)."""
import numpy as np
from sbdlab import scoring
import e05_autoshot_decoders as E5
import e04_candidates_features_fusion as E4


def test_hysteresis_with_equal_thresholds_is_the_global_threshold():
    rng = np.random.default_rng(2)
    for _ in range(100):
        p = rng.random(200) ** 4
        assert np.array_equal(E5.dec_hyst(p, 0.296, 0.296), E5.dec_global(p, 0.296))
        assert np.array_equal(E5.dec_global(p, 0.296), scoring.official_autoshot_scenes(p))


def test_minshot_zero_is_official_and_peaks_are_hard_cuts_far_apart():
    rng = np.random.default_rng(3)
    for _ in range(100):
        p = rng.random(300) ** 4
        assert np.array_equal(E5.dec_minshot(p, 0), scoring.official_autoshot_scenes(p))
        b = scoring.bounds_of_scenes(E5.dec_peaks(p, 0.3, 3))
        assert all(y == x + 1 for x, y in b) and all(b2[0] - b1[0] > 3 for b1, b2 in zip(b, b[1:]))


def test_merge_keeps_one_candidate_per_event_with_priority():
    c = [dict(a=100, b=101, kind="rescue", rank=3), dict(a=101, b=102, kind="omni", rank=1, lab_hard_cut=1),
         dict(a=102, b=103, kind="as_low", rank=2), dict(a=200, b=201, kind="as_base", rank=0)]
    m = E4.merge(c)
    assert [(r["a"], r["b"]) for r in m] == [(101, 102), (200, 201)]
    assert m[0]["in_omni"] == m[0]["in_rescue"] == m[0]["in_as_low"] == 1 and m[0]["n_sources"] == 3 and m[0]["omni_hard"] == 1


def test_event_aware_labels_give_one_positive_per_real_cut():
    gt = np.array([[0, 99], [100, 199], [205, 299]])                 # hard (99,100) and gradual (199,205)
    ab = np.array([[98, 99], [99, 100], [100, 101], [198, 199], [203, 206], [250, 251]])
    y = E4.event_aware(ab, gt)
    assert y.tolist() == [0, 1, 0, 0, 1, 0]
