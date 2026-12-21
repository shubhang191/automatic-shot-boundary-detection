"""PERSIST v1.2.0 (Lin et al., BMVC 2026) on the 48x27 SHOT200 frame caches, and its per-frame outputs.

Only 48x27 RGB caches of the FULL frame exist for this study; the original MP4s are not available. PERSIST's own
pipeline decodes a video, resizes the short side to 128, centre-crops 112x112 and lets its backbone resize the crop to
27x48. Two input variants were fixed before any PERSIST result was looked at:

  crop (primary)      each cache frame goes through PERSIST's own ``preprocess`` unchanged (short side to 128, centre
                      crop 112), so the network sees the central square it was trained on, squeezed to 27x48 exactly as
                      in training, but built from about 24x24 cache pixels instead of 112x112 decoded pixels.
  full (sensitivity)  the 27x48 cache frame is given to the network directly (the backbone resize is the identity):
                      the whole 16:9 frame at the cache's full resolution, in a geometry PERSIST was not trained on.

Inference always uses PERSIST's own sliding windows (64 frames, stride 16, keep the central 16) with ``edges="full"``
so every frame is scored. The paper's protocol (``edges="paper"``) scores only the centres of complete windows; its
scores are identical on those frames (same windows), so ``paper_mask`` reproduces it by zeroing the other frames.
"""
import numpy as np

GATE_KEYS = ("change", "transient", "return", "joint")   # PERSIST's TRCS gates (trcs_change, trcs_innov, ...)
CLIP_LEN, STRIDE, KEEP = 64, 16, 16


def load(model_dir, ensemble=False, threads=4):
    import torch, persist_sbd
    torch.set_num_threads(threads)
    return persist_sbd.load(str(model_dir), device="cpu", ensemble=ensemble)


def prepared(frames, mode):
    """The frames the network receives for one input variant (see module docstring)."""
    from persist_sbd.video import preprocess
    if mode == "crop":
        return (preprocess(np.asarray(f), 128, 112) for f in frames)
    if mode == "full":
        return (np.ascontiguousarray(f) for f in frames)
    raise ValueError(mode)


def run_video(detector, frames, mode, batch_size=2):
    """dict(probs, change, transient, return, joint) as float32 arrays of len(frames); all frames covered."""
    from persist_sbd import infer
    probs, gates, covered = infer.run(detector.model, prepared(frames, mode), detector.device, CLIP_LEN, STRIDE, KEEP,
                                      "full", batch_size)
    assert len(probs) == len(frames) and covered.all()
    out = {"probs": probs.astype(np.float32)}
    out.update({k: gates[k].astype(np.float32) for k in GATE_KEYS})
    return out


def paper_mask(n):
    """Frames PERSIST's paper protocol scores: the central 16 frames of every complete 64-frame window (stride 16)."""
    m = np.zeros(n, bool)
    if n < CLIP_LEN:
        return m
    last = STRIDE * ((n - CLIP_LEN) // STRIDE)
    m[(CLIP_LEN - KEEP) // 2:last + (CLIP_LEN - KEEP) // 2 + KEEP] = True
    return m


def paper_scenes(probs, thr=0.5):
    """The paper's evaluation path: frames with p >= thr on the paper coverage are transition frames; scenes are the
    runs between them (PERSIST train/metric.py predictions_to_scenes, the TransNetV2/AutoShot rule)."""
    p = np.where(paper_mask(len(probs)), probs, 0.0)
    on = (p >= thr).astype(np.int8)
    n = len(on)
    d = np.diff(on)
    rises = np.flatnonzero(d == 1) + 1
    falls = np.flatnonzero(d == -1) + 1
    starts = np.concatenate([[0], falls]) if on[0] == 0 else falls
    sc = []
    if len(rises):
        sc.append(np.stack([starts[:len(rises)], rises], 1))
    if on[-1] == 0:
        sc.append(np.array([[starts[-1], n - 1]]))
    if not sc:
        return np.array([[0, n - 1]], np.int64)
    return np.concatenate(sc).astype(np.int64)


def package_scenes(probs, thr=0.5):
    """The persist_sbd package decoder (Result.shots: merged runs, boundary at the run midpoint) as scenes."""
    from persist_sbd import infer
    return np.array(infer.shots(np.asarray(probs, np.float32), thr), np.int64).reshape(-1, 2)
