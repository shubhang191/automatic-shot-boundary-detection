"""Synthetic checks that the flow and gradual features measure what PREREGISTRATION.md says they measure."""
import numpy as np
from r2lab import flow, gradual


def _texture(seed):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (27, 48, 3)).astype(np.float32)
    import cv2
    return np.clip(cv2.GaussianBlur(img, (5, 5), 1.5), 0, 255).astype(np.uint8)


def test_flow_explains_a_pan_but_not_a_cut():
    a = _texture(0); pan = np.roll(a, 1, axis=1); cut = _texture(1)
    g = flow.grey(np.stack([a, pan, cut]))
    F = flow.flow(g[0], g[1]); r, d = flow.residuals(g[0], g[1], F)
    assert r / (d + 1) < 0.3 and flow.affine_r2(F) > 0.9
    F2 = flow.flow(g[0], g[2]); r2, d2 = flow.residuals(g[0], g[2], F2)
    assert r2 / (d2 + 1) > 0.5 and flow.affine_r2(F2) < flow.affine_r2(F)
    assert flow.fb_error(F, flow.flow(g[1], g[0])) < flow.fb_error(F2, flow.flow(g[2], g[0]))


def test_flow_features_shape_and_transient_signal():
    shot = [np.roll(_texture(3), k, axis=1) for k in range(20)]
    frames = np.stack(shot[:10] + [np.full((27, 48, 3), 250, np.uint8)] + shot[11:])   # one-frame flash at 10
    X, g, sig = flow.table(frames, [(9, 10)])
    assert X.shape == (1, len(flow.FLOW_FEATS))
    skip = X[0, flow.FLOW_FEATS.index("fl_skip")]
    frames2 = np.stack(shot[:10] + [np.roll(_texture(4), k, axis=1) for k in range(10)])  # a real cut at 9|10
    X2, _, _ = flow.table(frames2, [(9, 10)])
    assert skip < X2[0, flow.FLOW_FEATS.index("fl_skip")]          # the flash does not persist, the cut does


def _feats(frames, a, b):
    g = flow.grey(frames); fs = flow.signals(g); s = gradual.signals(frames, g)
    return dict(zip(gradual.GRAD_FEATS, gradual.features(s, fs["res"], a, b)))


def test_dissolve_fade_and_cut_signatures():
    A, B = _texture(5).astype(np.float32), _texture(6).astype(np.float32)
    al = np.clip((np.arange(40) - 15) / 10.0, 0, 1)                               # dissolve over frames 15..25
    diss = np.stack([((1 - x) * A + x * B).astype(np.uint8) for x in al])
    cut = np.stack([A.astype(np.uint8)] * 20 + [B.astype(np.uint8)] * 20)
    lum = np.concatenate([np.ones(15), np.linspace(1, 0, 5), np.linspace(0, 1, 5), np.ones(15)])
    fade = np.stack([(A * x).astype(np.uint8) for x in lum])
    fd, fc, ff = _feats(diss, 15, 25), _feats(cut, 19, 20), _feats(fade, 17, 23)
    assert fd["g_dis_mix"] > 0.3 > fc["g_dis_mix"]
    assert fd["g_var_dip"] > fc["g_var_dip"]
    assert fd["g_spread_8"] > 1.5 and 0.85 < fc["g_spread_8"] <= 1.0      # 1 / (1 + 0.01 / jump) for a cut
    assert ff["g_dip"] > 0.5 and fc["g_dip"] < 0.05
    assert ff["g_mono_pre"] < 0 < ff["g_mono_post"]


def test_gradual_candidates_find_a_dissolve():
    A = _texture(7).astype(np.float32) * [1.0, 0.3, 0.3]; B = _texture(8).astype(np.float32) * [0.3, 0.3, 1.0]   # red, blue
    al = np.clip((np.arange(120) - 55) / 10.0, 0, 1)
    frames = np.stack([((1 - x) * A + x * B).astype(np.uint8) for x in al])
    g = flow.grey(frames); s = gradual.signals(frames, g)
    cands, D = gradual.gradual_candidates(s["H"])
    assert len(cands) == 1 and 52 <= cands[0][0] + 1 <= 66
