"""Grouped folds keep related videos together; nested CV never trains on its test videos; bootstrap sanity."""
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from conftest import random_scenes
from sbdlab import stats, data, cv, scoring


def test_group_folds_keep_groups_together_and_are_deterministic():
    vids = [f"v{i}" for i in range(50)]
    groups = data.video_groups(vids, extra_groups=[("v1", "v2", "v3"), ("v10", "v40")])
    f1 = stats.group_folds(groups, 5, seed=3); f2 = stats.group_folds(groups, 5, seed=3)
    assert f1 == f2 and set(f1) == set(vids)
    assert f1["v1"] == f1["v2"] == f1["v3"] and f1["v10"] == f1["v40"]
    sizes = np.bincount(list(f1.values()), minlength=5); assert sizes.min() >= 8


def test_exact_duplicates_always_share_a_group():
    vids = list(data.EXACT_DUPLICATE_GROUPS[0]) + ["x"]
    g = data.video_groups(vids)
    assert g[vids[0]] == g[vids[1]] != g["x"]
    for seed in range(20):
        f = stats.group_folds(g, 5, seed); assert f[vids[0]] == f[vids[1]]


def test_paired_bootstrap_basic_properties():
    per = {f"v{i}": np.array([10, 2, 3]) for i in range(30)}
    r = stats.paired_bootstrap(per, per)
    assert r["delta_f1"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0
    better = {k: np.array([12, 1, 1]) for k in per}
    r = stats.paired_bootstrap(better, per); assert r["ci_low"] > 0 and r["verdict"] == "A better"
    with pytest.raises(AssertionError):
        stats.paired_bootstrap(per, {"other": np.array([1, 0, 0])})


class RecordingModel(BaseEstimator, ClassifierMixin):
    """Predicts from feature 0 and records which videos (feature 1) it was trained on."""
    seen = []
    def fit(self, X, y):
        RecordingModel.seen.append(set(X[:, 1].astype(int).tolist())); self.classes_ = np.array([0, 1]); return self
    def predict_proba(self, X):
        return np.stack([1 - X[:, 0], X[:, 0]], 1)


def _tables(rng, n_videos=25):
    tabs, gt = {}, {}
    for i in range(n_videos):
        v = f"v{i:02d}"; n = 300; g = random_scenes(rng, n, 6, 0.0); gt[v] = g
        true = scoring.bounds_of_scenes(g)
        fake = [(a, a + 1) for a in rng.choice(np.arange(20, 280), 4, replace=False)]
        ab = sorted(set(true + fake))
        if i == 0: ab = []                                            # a video without any candidate must still be scored
        y = np.array([int(x in true) for x in ab]); X = np.stack([y.astype(float), np.full(len(ab), i)], 1) if ab else np.zeros((0, 2))
        tabs[v] = dict(n=n, ab=np.array(ab, int).reshape(-1, 2), X=X, y=y)
    return tabs, gt


def test_nested_cv_never_trains_on_test_videos_and_counts_every_event():
    rng = np.random.default_rng(0); tabs, gt = _tables(rng); vids = sorted(tabs)
    groups = {v: v for v in vids}; fold_of = stats.group_folds(groups, 5, seed=0)
    RecordingModel.seen = []
    per, taus, _ = cv.oof(tabs, vids, gt, RecordingModel(), fold_of, groups, inner_seed=1)
    assert len(RecordingModel.seen) == 5 * 4
    for k in range(5):                                                # 3 inner fits + 1 outer fit per fold, all on training videos
        test_ids = {int(v[1:]) for v in vids if fold_of[v] == k}
        for s in RecordingModel.seen[4 * k:4 * k + 4]: assert not (s & test_ids)
    assert set(per) == set(vids)
    assert all(per[v][0] + per[v][2] == len(gt[v]) - 1 for v in vids)
    assert per["v00"][0] == 0 and per["v00"][2] == len(gt["v00"]) - 1
    c = sum(per[v] for v in vids if v != "v00"); assert c[1] == 0 and c[2] == 0   # a perfect feature gives a perfect verifier
