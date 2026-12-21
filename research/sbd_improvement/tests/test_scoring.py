"""The research scorer must be the official AutoShot scorer, event for event."""
import numpy as np
import pytest
from conftest import REPO, extract_function, random_scenes
from sbdlab import scoring

UTILS = REPO / "third_party" / "autoshot" / "utils.py"
official_eval = extract_function(UTILS, "evaluate_scenes")
official_p2s = extract_function(UTILS, "predictions_to_scenes")


@pytest.mark.parametrize("tol", [0, 1, 2, 3])
def test_counts_equal_official_evaluate_scenes(tol):
    rng = np.random.default_rng(tol)
    for _ in range(300):
        n = int(rng.integers(60, 400))
        gt = random_scenes(rng, n, int(rng.integers(0, 12)))
        pred = random_scenes(rng, n, int(rng.integers(0, 12)))
        _, _, _, (tp, fp, fn) = official_eval(gt, pred, n_frames_miss_tolerance=tol)
        assert list(scoring.count(gt, pred, tol)) == [tp, fp, fn]


def test_autoshot_decoder_equals_official_predictions_to_scenes():
    rng = np.random.default_rng(1)
    for _ in range(300):
        p = rng.random(int(rng.integers(2, 300))) ** 3
        for thr in (0.1, 0.296, 0.5):
            assert np.array_equal(scoring.official_autoshot_scenes(p, thr), official_p2s((p > thr).astype(np.uint8)))


def test_ignore_spans_remove_events_on_both_sides():
    gt = np.array([[0, 9], [10, 19], [20, 29], [30, 39]])          # cuts (9,10) (19,20) (29,30)
    pred = np.array([[0, 9], [10, 24], [25, 39]])                   # (9,10) hit, (24,25) false, (19,20) and (29,30) missed
    assert list(scoring.count(gt, pred)) == [1, 1, 2]
    assert list(scoring.count_with_ignore(gt, pred, [])) == [1, 1, 2]
    assert list(scoring.count_with_ignore(gt, pred, [[18, 26]])) == [1, 0, 1]   # removes GT (19,20) and predicted (24,25)
    assert list(scoring.count_with_ignore(gt, pred, [[0, 39]])) == [0, 0, 0]


def test_scenes_from_cuts_skips_overlaps_and_spans_video():
    sc = scoring.scenes_from_cuts([(10, 11), (10, 12), (30, 35), (50, 51)], 60)
    assert sc.tolist() == [[0, 10], [11, 30], [35, 50], [51, 59]]
    assert scoring.scenes_from_cuts([], 5).tolist() == [[0, 4]]


def test_every_ground_truth_event_is_counted():
    rng = np.random.default_rng(7)
    for _ in range(100):
        n = 200; gt = random_scenes(rng, n, 8); pred = random_scenes(rng, n, 5)
        tp, fp, fn = scoring.count(gt, pred)
        assert tp + fn == len(gt) - 1 and tp + fp == len(pred) - 1
