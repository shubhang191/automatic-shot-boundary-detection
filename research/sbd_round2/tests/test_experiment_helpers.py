"""Helpers shared by the experiment scripts: event assignment, per-kind hits, the comparison bundle, sharding."""
import numpy as np
from r2lab import candidates as C, common
from sbdlab import scoring


def test_event_assignment_matches_round1_event_aware_labels():
    import e04_candidates_features_fusion as E4
    rng = np.random.default_rng(3)
    for _ in range(200):
        n = 300
        cuts = sorted({int(x) for x in rng.integers(5, 290, 8)})
        gt = scoring.scenes_from_cuts([(a, a + int(rng.integers(1, 5))) for a in cuts], n)
        starts = np.sort(rng.integers(1, 295, 15)); ab = np.stack([starts, starts + rng.integers(1, 4, 15)], 1)
        asg = C.event_assignment(ab, gt)
        assert np.array_equal(np.array([a is not None for a in asg], int), E4.event_aware(ab, gt))
        for (a, b), g in zip(ab, asg):
            if g is not None:   # the assigned transition overlaps the candidate (half-frame widening)
                assert a - 0.5 <= g[1] + 0.5 and b + 0.5 >= g[0] - 0.5


def test_kind_hits_counts_hard_and_gradual_events():
    gt = np.array([[0, 9], [10, 19], [23, 40]])          # (9, 10) hard cut, (19, 23) gradual
    assert common.kind_hits(gt, gt) == dict(hard_hits=1, hard_n=1, grad_hits=1, grad_n=1)
    one = np.array([[0, 9], [10, 40]])
    assert common.kind_hits(gt, one) == dict(hard_hits=1, hard_n=1, grad_hits=0, grad_n=1)


def test_compare_of_identical_arms_is_null():
    rng = np.random.default_rng(1)
    vids = [f"v{i}" for i in range(30)]; groups = {v: v for v in vids}
    per = [{v: rng.integers(0, 10, 3) for v in vids} for _ in range(3)]
    c = common.compare(per, per, groups)
    assert c["delta_f1"] == 0 and c["p_sign_flip"] == 1.0 and c["reps_positive"] == 0 and c["fp_rejection"] == 0


def test_shards_partition_the_videos():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("r01", Path(__file__).resolve().parents[1] / "experiments" / "r01_persist_inference.py")
    r01 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r01)
    sizes = {f"v{i}": int(s) for i, s in enumerate(np.random.default_rng(0).integers(100, 5000, 40))}
    r01.data = type("D", (), {"load_frames": staticmethod(lambda v, mmap=True: np.zeros((sizes[v], 1)))})
    parts = [r01.shard_of(sorted(sizes), k, 4) for k in range(4)]
    assert sorted(sum(parts, [])) == sorted(sizes)
    loads = [sum(sizes[v] for v in p) for p in parts]
    assert max(loads) - min(loads) <= max(sizes.values())
