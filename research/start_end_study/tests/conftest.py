import importlib.util, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import se_data  # noqa: E402

spec = importlib.util.spec_from_file_location("xd_conftest", ROOT.parent / "cross_dataset_eval/tests/conftest.py"); XC = importlib.util.module_from_spec(spec); spec.loader.exec_module(XC)
synthetic_video = XC.synthetic_video


def fake_dataset(name, k=3, n=1500, seed=0, share=.5):
    """A small Dataset of made-up videos with all fields the study uses."""
    F, gt, tv, pred, probs = {}, {}, {}, {}, {}; rng = np.random.default_rng(seed); S = se_data.S
    for i in range(k):
        v = f"{name}_{i + 1:02d}"; F[v], gt[v], probs[v] = synthetic_video(n, seed=seed + i, mean_shot=70, gradual_share=share); c = S.bounds_of_scenes(gt[v])
        jit = lambda w: S.scenes_from_cuts([(a + (int(rng.integers(-w, w + 1)) if b > a + 1 else 0), b + (int(rng.integers(-w, w + 1)) if b > a + 1 else 0)) for a, b in c], n)
        o = S.scenes_from_cuts([x for x in S.bounds_of_scenes(jit(1)) if rng.random() < .9] + [(15, 16)], n)
        point = lambda s: S.scenes_from_cuts([((a + b) // 2, (a + b) // 2 + 1) for a, b in S.bounds_of_scenes(s)], n)
        tv[v] = jit(2); pred[v] = {se_data.AUTOSHOT: point(o), se_data.OMNI: o, se_data.TINY: point(o)}
    return se_data.Dataset(name, list(F), gt, tv, pred, {v: v for v in F}, F.__getitem__, probs, length={v: n for v in F})


@pytest.fixture(scope="session")
def ds(): return fake_dataset("toy")
