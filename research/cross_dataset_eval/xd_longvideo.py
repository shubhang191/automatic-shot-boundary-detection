"""Memory-safe replays of the production and research feature code for videos of 70,000+ frames.

The original functions convert the whole video to float32 (1.1 GB per copy for a 50-minute episode, several copies at a
time). Nothing in the repository is edited. Instead:
  * Frames48 wraps the uint8 array (usually a memory map) and gives ``frames.astype(np.float32) / 255.0`` as a lazy view
    that converts only the frames that are read;
  * its whole-video mean and standard deviation are accumulated in float64, so they differ from numpy's float32 result
    only by that result's own rounding (about 1e-7; every other number is bit-identical);
  * ``long_video_mode()`` swaps, for the duration of one call, the three functions that difference the whole video
    (frame_signals in both verifier modules and snap) for chunked versions with the same arithmetic.
tests/test_long_video.py compares every replay with the original on the same input.
"""
from contextlib import contextmanager
import numpy as np
import xd_env  # noqa: F401  (sets the import paths)
from sbdlab import legacy

CHUNK = 2000             # frames converted to float at a time (about 31 MB per float32 copy)


class LazyFloat:
    """uint8 frames seen as float32 (optionally divided by a constant); slices are real arrays."""
    dtype = np.dtype(np.float32)

    def __init__(self, arr, div=None):
        self._a, self._div = arr, div
        self.shape, self.ndim = arr.shape, arr.ndim

    def __len__(self): return len(self._a)

    def __truediv__(self, x):
        if self._div is not None:
            raise TypeError("only one division is supported")
        return LazyFloat(self._a, x)

    def __getitem__(self, i):
        x = np.asarray(self._a[i]).astype(np.float32)
        return x if self._div is None else x / self._div

    def _moments(self):
        """(mean, variance) over every value, accumulated in float64."""
        n = int(np.prod(self.shape)); t1 = t2 = 0.0
        for s in range(0, len(self), CHUNK):
            x = self[s:s + CHUNK].astype(np.float64).ravel(); t1 += float(x.sum()); t2 += float(x @ x)
        return t1 / n, max(t2 / n - (t1 / n) ** 2, 0.0)

    def mean(self): return np.float32(self._moments()[0])

    def std(self): return np.float32(np.sqrt(self._moments()[1]))


class Frames48:
    """(T, 27, 48, 3) uint8 frames for the legacy verifier code. ``astype(np.float32)`` is lazy; everything else is numpy."""
    def __init__(self, arr):
        if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[1:] != (27, 48, 3) or len(arr) < 1:
            raise ValueError(f"expected nonempty uint8 (T, 27, 48, 3) frames, got {arr.dtype} {arr.shape}")
        self._a = arr; self.shape, self.dtype, self.ndim = arr.shape, arr.dtype, arr.ndim

    def __len__(self): return len(self._a)

    def __getitem__(self, i): return np.asarray(self._a[i])

    def astype(self, dt):
        if np.dtype(dt) != np.float32:
            raise TypeError(f"whole-video conversion to {np.dtype(dt)} is not memory-safe")
        return LazyFloat(self._a)

    def __array__(self, dtype=None, copy=None):
        return np.array(self._a, dtype=dtype) if copy else np.asarray(self._a, dtype=dtype)


def frame_signals(F, p):
    """sbd_verifier3.frame_signals with the frame differences computed in chunks."""
    T = len(F)
    pp = np.zeros(T, np.float32); m = min(T, len(p)); pp[:m] = np.asarray(p, np.float32)[:m]
    d1 = np.zeros(T, np.float32); d2 = np.zeros(T, np.float32); b1 = np.zeros(T, np.float32); br = np.zeros(T, np.float32)
    for s in range(0, T, CHUNK):
        e = min(s + CHUNK, T); lo = max(s - 2, 0); X = F[lo:e]
        br[s:e] = X[s - lo:].mean(axis=(1, 2, 3))
        s1, s2 = max(s, 1), max(s, 2)
        if e > s1: d1[s1:e] = np.abs(X[s1 - lo:] - X[s1 - 1 - lo:e - 1 - lo]).mean(axis=(1, 2, 3))
        if e > s2: d2[s2:e] = np.abs(X[s2 - lo:] - X[s2 - 2 - lo:e - 2 - lo]).mean(axis=(1, 2, 3))
    if T > 1: b1[1:] = np.abs(br[1:] - br[:-1])
    med = float(np.median(d1[1:])) if T > 1 else 0.0
    rel = (np.clip(d1 / (med + 1e-3), 0, 10) / 10).astype(np.float32)
    return dict(p=pp, d1=d1, d2=d2, b1=b1, rel=rel)


def frame_diff(frames):
    """sbdlab.legacy.frame_diff in chunks (the curve sbd_refine.snap uses)."""
    n = len(frames); d = np.zeros(n, np.float32)
    for s in range(1, n, CHUNK):
        e = min(s + CHUNK, n); d[s:e] = legacy.frame_diff(np.asarray(frames[s - 1:e]))[1:]
    return d


def _snap(scenes, frames, w=8, min_ratio=1.5):
    return legacy.snap_with_diff(scenes, frame_diff(frames), w, min_ratio)


@contextmanager
def long_video_mode():
    """In-memory only: the source files and their hashes stay as they are, and the originals are always restored."""
    _, V3, VO, _ = legacy.modules()
    saved = (V3.frame_signals, VO.frame_signals, VO.snap)
    V3.frame_signals = VO.frame_signals = frame_signals; VO.snap = _snap
    try:
        yield
    finally:
        V3.frame_signals, VO.frame_signals, VO.snap = saved


class LazyGrey:
    """uint8 grey frames read as float32, for r2lab.gradual.features."""
    def __init__(self, g): self._g = g
    def __len__(self): return len(self._g)
    def __getitem__(self, i): return np.asarray(self._g[i]).astype(np.float32)


def gradual_signals(frames, grey):
    """r2lab.gradual.signals, called on chunks; the adjacent histogram distance is then taken on the joined histograms."""
    from r2lab import gradual
    parts = [gradual.signals(np.asarray(frames[s:s + CHUNK]), grey[s:s + CHUNK]) for s in range(0, len(frames), CHUNK)]
    Y, S, H = (np.concatenate([q[k] for q in parts]) for k in ("Y", "S", "H"))
    h = (0.5 * np.abs(np.diff(H, axis=0)).sum(1)).astype(np.float32) if len(H) > 1 else np.zeros(0, np.float32)
    return dict(Y=Y, S=S, H=H, h=h, grey=LazyGrey(grey))


def b3_features(probs, frames, engine, local_names):
    """B3's own candidates and 46 features (sbdlab.rescue_verifier, unchanged code). Returns (ab, X46)."""
    from sbdlab import rescue_verifier as RV
    with long_video_mode():
        ab, X, _ = RV.candidates_and_features(probs, Frames48(frames), engine, local_names)
    return ab, X


def gradual_features(frames, ab):
    """The 13 gradual features X6 adds (r2lab.flow residual ratio + r2lab.gradual)."""
    from r2lab import flow, gradual
    g = flow.grey(frames); res = flow.signals(g)["res"]
    return gradual.table(gradual_signals(frames, g), res, ab)


def tinycut_features(L, frames, chunk=4000, margin=64):
    """The 31 inputs of Clean TinyCut S in chunks. Every column looks at most 8 frames around its frame, except the two
    running-average columns (11, 12), which depend on the whole past and are therefore recomputed over the full video."""
    from sbdlab import tinycut
    T = len(frames)
    if T < 3:
        return tinycut.features(L, np.asarray(frames))
    out = np.zeros((T, 31), np.float32)
    for s in range(0, T, chunk):
        e = min(s + chunk, T); lo, hi = max(s - margin, 0), min(e + margin, T)
        out[s:e] = tinycut.features(L, np.asarray(frames[lo:hi]))[s - lo:e - lo]
    out[:, 11] = L.ema_rel(out[:, 0].astype(np.float64), 0.03)
    out[:, 12] = L.ema_rel(out[:, 2].astype(np.float64), 0.08)
    return out
