"""The research code reads production artifacts read-only: the digests it checks must equal the ones the application
enforces, and its re-implementations must make the same decisions as the production functions."""
import sys
import numpy as np
from conftest import REPO, extract_function, extract_assignment, random_scenes
from sbdlab import legacy, tinycut, data


def test_bundle_digests_match_the_application():
    app = extract_assignment(REPO / "src" / "legacy_python" / "integration_adapter.py", "BUNDLES")
    assert app["autoshot"] == legacy.BUNDLES["autoshot"] and app["omnishotcut"] == legacy.BUNDLES["omni"]


def test_tinycut_digests_match_the_application():
    known = extract_assignment(REPO / "src" / "sbd_app" / "config.py", "KNOWN_HASHES")
    assert known["tinycut"] == tinycut.DIGESTS["tinycut"] and known["decoder"] == tinycut.DIGESTS["decoder"]


def test_production_artifacts_are_unchanged():
    for name, digest in legacy.BUNDLES.values():
        assert data.sha256(legacy.BUNDLE_DIR / name) == digest
    assert data.sha256(tinycut.CKPT) == tinycut.DIGESTS["tinycut"] and data.sha256(tinycut.DECODER) == tinycut.DIGESTS["decoder"]


def test_snap_with_precomputed_diff_equals_production_snap():
    sys.path.insert(0, str(legacy.LEGACY)); import sbd_refine
    rng = np.random.default_rng(5)
    for _ in range(60):
        n = int(rng.integers(40, 160)); frames = rng.integers(0, 256, (n, 27, 48, 3), dtype=np.uint8)
        sc = random_scenes(rng, n, int(rng.integers(1, 8)))
        for w in (0, 3, 8):
            a, ma = sbd_refine.snap(sc, frames, w=w); b, mb = legacy.snap_with_diff(sc, legacy.frame_diff(frames), w=w)
            assert np.array_equal(a, b) and ma == mb


def test_label_rule_equals_repository_rule():
    repo_label = extract_function(REPO / "third_party" / "sbdv2" / "python" / "sbdv_train.py", "_label")
    rng = np.random.default_rng(9)
    for _ in range(200):
        gt = random_scenes(rng, 300, 8); a = int(rng.integers(0, 295)); b = a + int(rng.integers(1, 5))
        assert legacy.label(a, b, gt) == repo_label(a, b, gt)
