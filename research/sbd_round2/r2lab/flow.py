"""Cheap dense optical flow on the 48x27 frames and the ten pre-registered flow features (PREREGISTRATION.md, X3).

Flow: OpenCV Farnebäck on grey frames with fixed parameters. For a pair (i, j), r(i, j) is the mean absolute difference
between frame i and frame j warped onto i by the flow i->j (the change motion cannot explain) and d(i, j) the raw mean
absolute difference; statistics exclude a 2-pixel border, where warping has no data.
"""
import cv2
import numpy as np

FARNEBACK = dict(pyr_scale=0.5, levels=2, winsize=7, iterations=3, poly_n=5, poly_sigma=1.1, flags=0)
BORDER = 2
FLOW_FEATS = ["fl_res", "fl_res_abs", "fl_fb", "fl_aff_r2", "fl_mag", "fl_ctx_mag", "fl_ctx_res", "fl_res_contrast",
              "fl_skip", "fl_cont"]
CTX = 8          # context pairs on each side
CONT = 3         # pairs used for motion continuity

_H, _W = 27, 48
_YY, _XX = np.mgrid[0:_H, 0:_W].astype(np.float32)
_IN = (slice(BORDER, _H - BORDER), slice(BORDER, _W - BORDER))
_A = np.stack([np.ones(((_H - 2 * BORDER) * (_W - 2 * BORDER))), _XX[_IN].ravel(), _YY[_IN].ravel()], 1)
_A_PINV = np.linalg.pinv(_A)


def grey(frames):
    return np.stack([cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in frames])


def flow(g0, g1):
    return cv2.calcOpticalFlowFarneback(g0, g1, None, **FARNEBACK)


def warp(img, F):
    """img sampled at x + F(x): the image of frame j aligned to frame i when F is the flow i->j."""
    return cv2.remap(img.astype(np.float32), _XX + F[..., 0], _YY + F[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def residuals(g0, g1, F):
    """(r, d): motion-compensated and raw mean absolute differences on the interior."""
    a = g0.astype(np.float32)
    r = float(np.abs(a - warp(g1, F))[_IN].mean())
    d = float(np.abs(a - g1.astype(np.float32))[_IN].mean())
    return r, d


def fb_error(F_ab, F_ba):
    back = cv2.remap(F_ba, _XX + F_ab[..., 0], _YY + F_ab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return float(np.linalg.norm(F_ab + back, axis=2)[_IN].mean())


def affine_r2(F):
    """Share of the flow field's energy explained by one affine (6-parameter) motion model, relative to zero motion
    (uncentred R^2): about 1 for a camera pan, zoom or rotation, low for an incoherent field such as the flow across a cut.
    (The centred R^2 is about 0 for a pure pan, because a constant field has no spatial variation to explain.)"""
    u = F[..., 0][_IN].ravel().astype(np.float64); v = F[..., 1][_IN].ravel().astype(np.float64)
    ru = u - _A @ (_A_PINV @ u); rv = v - _A @ (_A_PINV @ v)
    tot = (u ** 2).sum() + (v ** 2).sum()
    return float(1.0 - ((ru ** 2).sum() + (rv ** 2).sum()) / (tot + 1e-3))


def signals(g):
    """Per consecutive pair t -> t+1 (t = 0..n-2): median flow magnitude, residual ratio r/(d+1), mean flow vector."""
    n = len(g); mag = np.full(max(n - 1, 0), np.nan, np.float32); res = mag.copy(); vec = np.zeros((max(n - 1, 0), 2), np.float32)
    for t in range(n - 1):
        F = flow(g[t], g[t + 1])
        r, d = residuals(g[t], g[t + 1], F)
        mag[t] = float(np.median(np.linalg.norm(F, axis=2)[_IN])); res[t] = r / (d + 1.0)
        vec[t] = F[_IN].reshape(-1, 2).mean(0)
    return dict(mag=mag, res=res, vec=vec)


def _pairs(n, lo, hi):
    return [t for t in range(lo, hi) if 0 <= t < n - 1]


def features(g, sig, a, b):
    """The ten flow features of candidate (a, b) (a = last frame of the outgoing shot, b = first frame of the next)."""
    n = len(g); a = int(np.clip(a, 0, n - 1)); b = int(np.clip(b, 0, n - 1))
    F_ab = flow(g[a], g[b]); F_ba = flow(g[b], g[a])
    r_ab, d_ab = residuals(g[a], g[b], F_ab)
    a1, b1 = max(a - 1, 0), min(b + 1, n - 1)
    r_skip, _ = residuals(g[a1], g[b1], flow(g[a1], g[b1]))
    ctx = _pairs(n, a - CTX, a) + _pairs(n, b, b + CTX)
    ctx_mag = float(np.median(sig["mag"][ctx])) if ctx else np.nan
    ctx_res = float(np.median(sig["res"][ctx])) if ctx else np.nan
    res = r_ab / (d_ab + 1.0)
    pre, post = _pairs(n, a - CONT, a), _pairs(n, b, b + CONT)
    if pre and post:
        m0, m1 = sig["vec"][pre].mean(0), sig["vec"][post].mean(0)
        cont = float(m0 @ m1 / (np.linalg.norm(m0) * np.linalg.norm(m1) + 0.01))
    else:
        cont = np.nan
    return [res, r_ab / 255.0, fb_error(F_ab, F_ba), affine_r2(F_ab), float(np.median(np.linalg.norm(F_ab, axis=2)[_IN])),
            ctx_mag, ctx_res, res - ctx_res, r_skip / (r_ab + 1.0), cont]


def table(frames, ab, g=None, sig=None):
    """(N, 10) flow features for the candidates ab of one video; also returns the per-pair signals for reuse."""
    g = grey(frames) if g is None else g
    sig = signals(g) if sig is None else sig
    X = np.array([features(g, sig, a, b) for a, b in ab], np.float32).reshape(-1, len(FLOW_FEATS))
    return X, g, sig
