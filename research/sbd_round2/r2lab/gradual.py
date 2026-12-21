"""Gradual-transition evidence on the 48x27 frames (PREREGISTRATION.md, X5): long-window colour-histogram change,
brightness progression (fades), dissolve patterns and flow residual over the span, plus a long-window peak detector
that proposes gradual candidates. All parameters are the pre-registered ones."""
import numpy as np
from scipy.stats import spearmanr

GRAD_FEATS = ["g_hist_4", "g_hist_8", "g_hist_16", "g_spread_8", "g_dip", "g_peak", "g_mono_pre", "g_mono_post",
              "g_var_dip", "g_dis_res", "g_dis_mix", "g_flow_res_span", "g_len"]
BINS = 4                                   # 4x4x4 joint RGB histogram


def signals(frames, grey):
    """Per-frame grey mean Y, grey standard deviation S, normalised 64-bin RGB histogram H, adjacent distance h."""
    f = np.asarray(frames)
    q = (f // (256 // BINS)).astype(np.int32)
    idx = (q[..., 0] * BINS + q[..., 1]) * BINS + q[..., 2]
    n, npx = len(f), f.shape[1] * f.shape[2]
    H = np.zeros((n, BINS ** 3), np.float32)
    for t in range(n):
        H[t] = np.bincount(idx[t].ravel(), minlength=BINS ** 3) / npx
    g = np.asarray(grey, np.float32)
    h = 0.5 * np.abs(np.diff(H, axis=0)).sum(1) if n > 1 else np.zeros(0, np.float32)
    return dict(Y=g.reshape(n, -1).mean(1), S=g.reshape(n, -1).std(1), H=H, h=h.astype(np.float32), grey=g)


def _clip(n, t):
    return int(np.clip(t, 0, n - 1))


def _hbar(H, lo, hi):
    n = len(H)
    return H[_clip(n, lo):_clip(n, hi) + 1].mean(0)


def _l1(x, y):
    return float(0.5 * np.abs(x - y).sum())


def _rng(n, lo, hi):
    return np.arange(_clip(n, lo), _clip(n, hi) + 1)


def features(sig, flow_res, a, b):
    """The 13 gradual features of candidate (a, b). flow_res = per-pair flow residual ratio (r2lab.flow.signals)."""
    Y, S, H, h, G = sig["Y"], sig["S"], sig["H"], sig["h"], sig["grey"]
    n = len(Y); a = _clip(n, a); b = _clip(n, b)
    gh = [_l1(_hbar(H, a - W - 1, a - W + 1), _hbar(H, b + W - 1, b + W + 1)) for W in (4, 8, 16)]
    hi_t = [t for t in range(a - 8, b + 8) if 0 <= t < len(h)]
    spread = gh[1] / ((h[hi_t].max() if hi_t else 0.0) + 0.01)
    y0, y1 = Y[_clip(n, a - 8)], Y[_clip(n, b + 8)]; mid = Y[_rng(n, a - 2, b + 2)]
    dip = (min(y0, y1) - mid.min()) / (max(y0, y1) + 1.0)
    peak = (mid.max() - max(y0, y1)) / (max(y0, y1) + 1.0)

    def mono(lo, hi):
        t = _rng(n, lo, hi)
        if len(t) < 3 or np.ptp(Y[t]) == 0:
            return 0.0
        return float(spearmanr(t, Y[t]).statistic)
    s0, s1 = _clip(n, a - 4), _clip(n, b + 4); t = _rng(n, a - 4, b + 4)
    lin = S[s0] + (S[s1] - S[s0]) * (t - s0) / max(s1 - s0, 1)
    var_dip = float((lin - S[t]).max() / (max(S[s0], S[s1]) + 1.0))
    E0 = G[_rng(n, a - 5, a - 3)].mean(0).ravel(); E1 = G[_rng(n, b + 3, b + 5)].mean(0).ravel()
    A = np.stack([E0, E1, np.ones_like(E0)], 1); Ap = np.linalg.pinv(A)
    res, mix = [], []
    for u in _rng(n, a - 1, b + 1):
        x = G[u].ravel(); c = Ap @ x; e = x - A @ c
        res.append(float(np.linalg.norm(e) / (np.linalg.norm(x - x.mean()) + 1e-6)))
        mix.append(float(min(abs(c[0]), abs(c[1])) / (abs(c[0]) + abs(c[1]) + 1e-6)))
    fr = [t for t in range(a - 1, b + 1) if 0 <= t < len(flow_res)]
    fspan = float(np.median(flow_res[fr])) if fr else np.nan
    return gh + [spread, dip, peak, mono(a - 8, a), mono(b, b + 8), var_dip, float(np.median(res)), float(max(mix)),
                 fspan, float(b - a)]


def table(sig, flow_res, ab):
    return np.array([features(sig, flow_res, a, b) for a, b in ab], np.float32).reshape(-1, len(GRAD_FEATS))


def long_window_curve(H):
    """D8(t): 0.5 * L1 between the mean histograms of frames t-8..t-6 and t+7..t+9 (boundary between t and t+1)."""
    n = len(H); D = np.zeros(n, np.float32)
    for t in range(n):
        D[t] = _l1(_hbar(H, t - 8, t - 6), _hbar(H, t + 7, t + 9))
    return D


def gradual_candidates(H, floor=0.15, k=3.0, nms=8):
    """Local maxima of D8 (within +-nms frames) with D8 >= median + k * MAD and D8 >= floor, as candidates (t-1, t+2)."""
    D = long_window_curve(H); n = len(D)
    if n < 2 * nms + 2:
        return [], D
    med = float(np.median(D)); mad = float(np.median(np.abs(D - med)))
    thr = max(floor, med + k * mad)
    out = []
    for t in range(1, n - 2):
        if D[t] < thr or D[t] < D[max(0, t - nms):min(n, t + nms + 1)].max():
            continue
        if out and t - out[-1] <= nms:          # equal maxima on a plateau: keep the first
            continue
        out.append(t)
    return [(t - 1, t + 2) for t in out if t - 1 > 0 and t + 2 < n - 1], D
