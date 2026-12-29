"""Ways to give an already accepted cut a start and an end. No method here adds or removes a cut: every method receives the
accepted transitions (a, b) and returns the same number of transitions with new ends (``respan``), so the point-wise
decision stays the detector's own and only the localisation is compared.
"""
import numpy as np
from se_data import S

SCALES, EDGE = (12, 24, 48, 96, 160), 3
GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def cuts_of(scenes): return S.bounds_of_scenes(scenes)


def respan(cuts, new, n):
    """Scenes with exactly one transition per accepted cut. A new span may not cross a neighbouring accepted cut; where two
    new spans overlap, they are split between the two cuts."""
    if not len(cuts): return np.array([[0, n - 1]], np.int64)
    out = []
    for i, ((a0, b0), (a, b)) in enumerate(zip(cuts, new)):
        lo = cuts[i - 1][1] if i else 0; hi = cuts[i + 1][0] if i + 1 < len(cuts) else n - 1
        a = int(np.clip(a, lo, hi - 1)) if hi - 1 >= lo else a0; b = int(np.clip(b, a + 1, max(hi, a + 1))); out.append([a, b])
    for i in range(len(out) - 1):
        if out[i][1] > out[i + 1][0]:
            m = (cuts[i][1] + cuts[i + 1][0]) // 2; out[i][1] = min(out[i][1], m); out[i + 1][0] = max(out[i + 1][0], m)
            if out[i][0] >= out[i][1]: out[i] = list(cuts[i])
            if out[i + 1][0] >= out[i + 1][1]: out[i + 1] = list(cuts[i + 1])
    s = [0] + [b for _, b in out]; e = [a for a, _ in out] + [n - 1]
    sc = np.array([s, e], np.int64).T
    if (sc[:, 1] < sc[:, 0]).any(): raise RuntimeError("respan produced crossing scenes")
    return sc


def overlaps(x, y, tol=2): return x[0] - tol <= y[1] and y[0] <= x[1] + tol


def fusion(cuts, other_cuts):
    """AutoShot's decision with OmniShotCut's start and end: the nearest OmniShotCut transition that overlaps (+-2 frames)."""
    out = []
    for x in cuts:
        c = [o for o in other_cuts if overlaps(x, o)]
        out.append(min(c, key=lambda o: abs(o[0] + o[1] - x[0] - x[1])) if c else x)
    return out


def runs(on):
    d = np.diff(np.concatenate([[0], np.asarray(on, np.int8), [0]])); return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


def run_span(cuts, score, thr, tol=2):
    """Longest run of score > thr that touches the accepted cut (+-tol frames). AutoShot's labels mark frames a ... b-1 of a
    transition, so a run [s, e] means a = s and b = e + 1. Without such a run the cut keeps its own span."""
    s, e = runs(np.asarray(score) > thr); out = []
    for a, b in cuts:
        k = np.flatnonzero((s <= b - 1 + tol) & (e >= a - tol))
        j = k[np.argmax(e[k] - s[k])] if len(k) else None
        out.append((int(s[j]), int(e[j]) + 1) if j is not None else (a, b))
    return out


def fit_ramp(w):
    """(start, end, gain) of the 0 -> linear -> 1 curve closest to w: 0 up to index start, 1 from index end on. gain: how many
    times smaller its squared error is than the error of the best sudden step (1 = a hard cut explains the frames as well)."""
    n = len(w); t = np.arange(n, dtype=float); c = lambda x: np.concatenate([[0.0], np.cumsum(x)])
    W, W2, WT = c(w), c(w * w), c(w * t); a = np.arange(n - 1)[:, None]; b = np.arange(1, n)[None]
    m = np.maximum(b - a - 1, 0); L = np.maximum(b - a, 1).astype(float)          # m frames strictly inside
    i0, i1 = a + 1, np.maximum(b, a + 1); sw, sw2 = W[i1] - W[i0], W2[i1] - W2[i0]; swt = (WT[i1] - WT[i0]) - a * sw
    ramp2 = m * (m + 1) * (2 * m + 1) / 6 / L ** 2
    sse = W2[a + 1] + (W2[n] - W2[b]) - 2 * (W[n] - W[b]) + (n - b) + sw2 - 2 * swt / L + ramp2
    sse = np.where(b > a, sse, np.inf); k = int(np.argmin(sse)); i, j = divmod(k, sse.shape[1])
    floor = 1e-6 * n; return i, j + 1, float((max(np.diagonal(sse).min(), 0) + floor) / (max(sse[i, j], 0) + floor))


def ramp_fits(frames, cuts, n):
    """[(start, end, gain)] for ``ramp_span``. Classical dissolve model without training. For growing windows around the cut, every frame is projected on the line
    from the clean old picture to the clean new picture, which gives 0 before, a ramp during and 1 after a dissolve. The
    smallest window that contains the whole ramp with some margin is used."""
    n = min(n, len(frames)); out = []
    for i, (a0, b0) in enumerate(cuts):
        lo = cuts[i - 1][1] if i else 0; hi = cuts[i + 1][0] if i + 1 < len(cuts) else n - 1; best = (a0, b0, 1.0)
        for w in SCALES:
            l, r = max(lo, a0 - w), min(hi, b0 + w, n - 1)
            if r - l < 4: break
            X = np.asarray(frames[l:r + 1], np.float32).reshape(r - l + 1, -1); k = min(EDGE, max(1, (r - l) // 4))
            A, B = X[:k].mean(0), X[-k:].mean(0); d = B - A; q = float(d @ d)
            if q < 1e-6 * d.size: continue
            s, e, gain = fit_ramp((X - A) @ d / q); m = max(2, w // 10)
            if overlaps((a0, b0), (l + s, l + e)): best = (l + s, l + e, gain)
            if (s >= m or l == lo) and (r - l - e >= m or r == hi): break
        out.append(best)
    return out


GAINS = (1, 1.25, 1.5, 2, 3, 4, 6, 10, 20)


def ramp_span(cuts, fits, gain):
    """The fitted ramp where it explains the frames at least ``gain`` times better than a sudden step, else the cut's own span."""
    return [(s, e) if g >= gain else c for c, (s, e, g) in zip(cuts, fits)]
