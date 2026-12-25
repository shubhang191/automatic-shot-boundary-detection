import os, sys
from pathlib import Path
import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import xd_env  # noqa: E402,F401  (sets the read-only import paths)

needs_engine = pytest.mark.skipif(not os.environ.get("SBDV2_LIB"), reason="set SBDV2_LIB to a libsbdv.so built from a scratch copy of third_party/sbdv2")
needs_data = pytest.mark.skipif(not os.environ.get("SBD_RESEARCH_DATA"), reason="SHOT200 research data not available (set SBD_RESEARCH_DATA)")


def synthetic_video(n, seed=0, mean_shot=60, gradual_share=0.3):
    """(frames uint8 (n, 27, 48, 3), scenes, AutoShot-like probabilities) with hard cuts, dissolves, noise and motion."""
    rng = np.random.default_rng(seed); cuts, t = [], 0
    while True:
        t += int(rng.integers(mean_shot // 2, mean_shot * 3 // 2)); g = int(rng.integers(3, 14)) if rng.random() < gradual_share else 0
        if t + g + 12 >= n: break
        cuts.append((t, t + g + 1)); t += g + 1
    k = len(cuts) + 1
    base = np.repeat(np.repeat(rng.integers(0, 256, (k, 3, 4, 3)), 9, 1), 12, 2).astype(np.float32)
    F = np.empty((n, 27, 48, 3), np.uint8); shot = np.zeros(n, int); p = np.clip(rng.normal(0.02, 0.02, n), 0, 1).astype(np.float32)
    for i, (a, b) in enumerate(cuts): shot[b:] = i + 1
    for f in range(n): F[f] = np.clip(np.roll(base[shot[f]], f // 4, 1) + rng.normal(0, 4, (27, 48, 3)), 0, 255)
    for i, (a, b) in enumerate(cuts):
        for f in range(a + 1, b):
            w = (f - a) / (b - a); F[f] = np.clip((1 - w) * base[i] + w * base[i + 1] + rng.normal(0, 4, (27, 48, 3)), 0, 255)
        u = rng.random()
        p[a:max(b - 1, a + 1)] = 0.9 if u < 0.7 else 0.2 if u < 0.9 else 0.03         # strong, weak or missed by the detector
    from sbdlab import scoring
    return F, scoring.scenes_from_cuts(cuts, n), p


@pytest.fixture(scope="session")
def long_video():
    return synthetic_video(5200, seed=3)
