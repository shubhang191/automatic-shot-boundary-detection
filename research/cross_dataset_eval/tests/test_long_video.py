"""Every chunked replay against the original function on the same 5,200-frame input, with chunk edges in awkward places."""
import numpy as np
import pytest
from conftest import needs_data, needs_engine, synthetic_video
import shot200_tables as S
import xd_longvideo as LV
from r2lab import flow, gradual
from sbdlab import data, legacy, rescue_verifier as RV, tinycut


@pytest.fixture(params=[997, 2000])
def chunk(request, monkeypatch):
    monkeypatch.setattr(LV, "CHUNK", request.param)


def test_frame_signals_and_moments(long_video, chunk):
    F, _, p = long_video; _, V3, _, _ = legacy.modules(); X = F.astype(np.float32) / 255.0; Z = LV.Frames48(F).astype(np.float32) / 255.0
    a, b = V3.frame_signals(X, p), LV.frame_signals(Z, p)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert abs(float(X.mean()) - float(Z.mean())) < 1e-6 and abs(float(X.std()) - float(Z.std())) < 1e-6
    assert np.array_equal(X[10:20], Z[10:20]) and np.array_equal(X[-1], Z[-1])


def test_whole_video_conversion_is_refused(long_video):
    with pytest.raises(TypeError): LV.Frames48(long_video[0]).astype(np.int16)


def test_snap_curve(long_video, chunk):
    assert np.array_equal(LV.frame_diff(long_video[0]), legacy.frame_diff(long_video[0]))


@needs_engine
def test_b3_and_gradual_features(long_video, chunk):
    F, _, p = long_video; eng, names = S.engine(); ab, X, _ = RV.candidates_and_features(p, F, eng, names); ab2, X2 = LV.b3_features(p, F, eng, names)
    assert len(ab) > 40 and np.array_equal(ab, ab2) and np.array_equal(X, X2, equal_nan=True)
    g = flow.grey(F); want = gradual.table(gradual.signals(F, g), flow.signals(g)["res"], ab)
    assert np.array_equal(want, LV.gradual_features(F, ab), equal_nan=True)


def test_legacy_python_verifiers(long_video, chunk):
    F, sc, p = long_video; _, V3, VO, _ = legacy.modules(); ba, bo = legacy.load_bundle("autoshot"), legacy.load_bundle("omni")
    rg, intra, prev = [], [], 0
    for s, e in sc:                                           # OmniShotCut-style ranges; one frame too early to exercise snap
        if s > prev: rg.append([prev, int(s)]); intra.append("Dissolve")
        rg.append([int(s), int(e) + 1]); intra.append("General"); prev = int(e) + 1
    inter = ["New_Start"] + ["Hard_Cut"] * (len(rg) - 1)
    a, b = V3.verify3(p, F, ba)[0], VO.verify_omni(rg, intra, inter, F, bo)[0]; saved = (V3.frame_signals, VO.frame_signals, VO.snap)
    with LV.long_video_mode():
        a2, b2 = V3.verify3(p, LV.Frames48(F), ba)[0], VO.verify_omni(rg, intra, inter, LV.Frames48(F), bo)[0]
    assert np.array_equal(a, a2) and np.array_equal(b, b2) and len(a) > 10 and len(b) > 10
    assert (V3.frame_signals, VO.frame_signals, VO.snap) == saved


def test_patches_are_restored_after_an_error():
    _, V3, VO, _ = legacy.modules(); saved = (V3.frame_signals, VO.frame_signals, VO.snap)
    with pytest.raises(KeyError):
        with LV.long_video_mode(): raise KeyError
    assert (V3.frame_signals, VO.frame_signals, VO.snap) == saved


def test_tinycut(long_video):
    F = long_video[0]; L, member, dec = tinycut.load(); a = tinycut.features(L, F); b = LV.tinycut_features(L, F, chunk=1111)
    assert np.abs(a - b).max() < 1e-5
    p, q = L.member_probs(member, a), L.member_probs(member, b)
    assert np.abs(p - q).max() < 1e-4 and L.decode(p, dec) == L.decode(q, dec) and len(L.decode(p, dec)) > 10


@needs_engine
def test_added_memory_stays_small():
    """20,000 frames are 78 MB of uint8 and 311 MB as float32; the original code holds several float copies."""
    from xd_methods import Stage
    F = np.tile(synthetic_video(2000, seed=5)[0], (10, 1, 1, 1)); p = np.tile(synthetic_video(2000, seed=5)[2], 10); eng, names = S.engine()
    LV.b3_features(p[:2000], F[:2000], eng, names)                        # imports and warm-up
    with Stage() as s: ab, _ = LV.b3_features(p, F, eng, names); LV.gradual_features(F, ab)
    if not s.result["peak_was_reset"]: pytest.skip("the kernel does not allow resetting the peak counter")
    assert s.result["rss_peak_mb"] - s.result["rss_start_mb"] < 400


@needs_data
@needs_engine
def test_real_shot200_caches():
    P = data.load_autoshot_probs(); eng, names = S.engine(); vids = S.videos()[:5]; assert vids
    for v in vids:
        fr = data.load_frames(v, mmap=False); ab, X, _ = RV.candidates_and_features(P[v], fr, eng, names); ab2, X2 = LV.b3_features(P[v], fr, eng, names)
        assert np.array_equal(ab, ab2) and np.array_equal(X, X2, equal_nan=True)
