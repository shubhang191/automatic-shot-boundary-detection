"""AutoShot with both of its outputs. The network was trained with two frame-wise targets: "one-hot" (one frame per
transition, used by every decoder so far) and "many-hot" (all frames of a transition). The released checkpoint contains
both layers; the application only reads the first."""
import numpy as np
import torch


def both_heads(detector, frames):
    """(one_hot, many_hot) probabilities. detector: xd_detectors.AutoShot; windows, batch and centre crop are unchanged."""
    idx = list(detector.windows(len(frames))); out = []
    with torch.inference_mode():
        for s in range(0, len(idx), detector.batch):
            x = np.stack([np.asarray(frames[int(i[0]):int(i[-1]) + 1])[i - i[0]] for i in idx[s:s + detector.batch]])
            y = detector.model(torch.from_numpy(x).to(detector.dev).permute(0, 4, 1, 2, 3).float())
            if not isinstance(y, tuple): raise RuntimeError("this AutoShot model has no many-hot output")
            out.append(torch.stack([torch.sigmoid(k).reshape(len(x), 100)[:, 25:75].reshape(-1) for k in y[:2]]).float().cpu().numpy())
    p = np.concatenate(out, 1)[:, :len(frames)].astype(np.float32)
    if p.shape[1] != len(frames) or not np.isfinite(p).all(): raise RuntimeError("AutoShot frame alignment failed")
    return p[0], p[1]


def cached_heads(detector, frames, path):
    """The same, saved as a small .npz so that an interrupted run continues where it stopped."""
    import os
    from pathlib import Path
    path = Path(path)
    if path.is_file():
        d = np.load(path)
        if len(d["one_hot"]) == len(frames): return d["one_hot"], d["many_hot"]
    p, q = both_heads(detector() if callable(detector) and not hasattr(detector, "model") else detector, frames)
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".part.npz"); np.savez_compressed(tmp, one_hot=p, many_hot=q); os.replace(tmp, path)
    return p, q
