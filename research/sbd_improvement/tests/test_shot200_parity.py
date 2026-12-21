"""With the SHOT200 research data present, the research loader and scorer must reproduce the frozen raw baselines."""
import numpy as np
from conftest import needs_data
from sbdlab import data, scoring


@needs_data
def test_inputs_match_recorded_checksums():
    assert all(ok for ok in data.verify_inputs().values())


@needs_data
def test_raw_baselines_reproduce_the_frozen_table():
    gt = data.load_gt(); assert len(gt) == 200 and sum(len(s) - 1 for s in gt.values()) == 2516
    P = data.load_autoshot_probs()
    c = sum(scoring.count(gt[v], scoring.official_autoshot_scenes(P[v])) for v in gt)
    assert c.tolist() == [2098, 377, 418]
    for which, want in (("v15", [1960, 592, 556]), ("preview", [2018, 613, 498])):
        o = data.load_omni(which)
        c = sum(scoring.count(gt[v], scoring.omni_to_gt_format(o[v]["predicted_ranges"], o[v]["intra_labels"])) for v in gt)
        assert c.tolist() == want
