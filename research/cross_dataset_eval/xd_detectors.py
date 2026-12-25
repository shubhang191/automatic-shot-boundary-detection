"""Base detectors for long videos on a GPU: the application's own windowing, architectures and decoders, unchanged.

Checkpoints are read from Drive after a SHA-256 check and are never copied into the repository.
"""
import sys
import numpy as np
import torch
import xd_env

OMNI_OUTPUTS = ("intra_clip_logits", "inter_clip_logits", "pred_shot_logits")


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class AutoShot:
    """src/sbd_app/detectors/autoshot.py with several 100-frame windows per forward pass (float32, central 50 frames)."""
    def __init__(self, ckpt, dev=None, batch=16, model=None):
        from sbd_app.detectors.autoshot import window_indices
        self.windows, self.batch, self.dev = window_indices, batch, dev or device()
        if model is None:
            xd_env.check_sha(ckpt, xd_env.AUTOSHOT_CKPT_SHA256, "AutoShot checkpoint")
            model = self.architecture()
            state = torch.load(ckpt, map_location="cpu", weights_only=True); state = state.get("net", state)
            model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
        self.model = model.to(self.dev).eval()

    @staticmethod
    def architecture():
        from sbd_app.detectors.base import import_file
        d = xd_env.REPO / "third_party" / "autoshot"
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        return import_file("sbd_autoshot_original", d / "supernet_flattransf_3_8_8_8_13_12_0_16_60.py").TransNetV2Supernet()

    def probs(self, frames):
        idx = list(self.windows(len(frames))); out = []
        with torch.inference_mode():
            for s in range(0, len(idx), self.batch):
                x = np.stack([np.asarray(frames[int(i[0]):int(i[-1]) + 1])[i - i[0]] for i in idx[s:s + self.batch]])
                y = self.model(torch.from_numpy(x).to(self.dev).permute(0, 4, 1, 2, 3).float())
                y = y[0] if isinstance(y, tuple) else y
                p = torch.sigmoid(y).reshape(len(x), 100).cpu().numpy()
                out.append(p[:, 25:75].reshape(-1))
        p = np.concatenate(out)[:len(frames)].astype(np.float32)
        if len(p) != len(frames) or not np.isfinite(p).all():
            raise RuntimeError("AutoShot frame alignment failed")
        return p


class _OnDevice:
    """The engine sends CPU windows and expects CPU outputs; this runs the model itself on the GPU in between."""
    def __init__(self, model, dev): self.model, self.dev = model.to(dev), dev

    def __call__(self, x):
        y = self.model(x.to(self.dev))
        return {k: y[k].float().cpu() for k in OMNI_OUTPUTS}


class OmniV15:
    """OmniShotCut v1.5 with its own pinned engine (window split, decoding and stitching unchanged, overlap 10). The native
    size video is a memory map, so the engine's windows are read from disk one at a time."""
    def __init__(self, ckpt, dev=None):
        d = str(xd_env.REPO / "third_party" / "omnishotcut_legacy_v15")
        if d not in sys.path:
            sys.path.insert(0, d)
        from sbd_omni_v15 import engine, label_correspondence as LC
        xd_env.check_sha(ckpt, xd_env.OMNI_V15_CKPT_SHA256, "OmniShotCut v1.5 checkpoint")
        model, self.args = engine.load_model(str(ckpt))
        self.engine, self.LC, self.model = engine, LC, _OnDevice(model, dev or device())

    @property
    def size(self): return int(self.args.process_width), int(self.args.process_height)

    def predict(self, video):
        ranges, ia, ie = self.engine._run_on_numpy(video, self.model, self.args, 10)
        return dict(ranges=[[int(a), int(b)] for a, b in ranges], intra=[self.LC.intra_int2string[int(x)] for x in ia],
                    inter=[self.LC.inter_int2string[int(x)] for x in ie])


class TinyCut:
    """Clean TinyCut S (31 features on the CPU, network on the CPU as in the application)."""
    def __init__(self):
        from sbdlab import tinycut
        self.L, self.member, self.decoder = tinycut.load()

    def probs(self, frames):
        import xd_longvideo as LV
        return np.asarray(self.L.member_probs(self.member, LV.tinycut_features(self.L, frames), dev="cpu"), np.float32)
