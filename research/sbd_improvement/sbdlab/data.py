"""Read-only access to the SHOT200 development data used in the historical experiments.

Expected layout under $SBD_RESEARCH_DATA (nothing is downloaded or written by this module):
  drive/gt_scenes_dict_baseline_v2.pickle      AutoShot SHOT test ground truth (200 videos, 2,516 boundaries)
  drive/autoshot_probs_SHOT.npz                 AutoShot per-frame probabilities (historical cache)
  drive/autoshot_results_optimized.json         AutoShot historical archive (provenance only)
  drive/omni_v15_results.json                   OmniShotCut v1.5 historical archive (ranges + labels)
  drive/omni_preview_results.json               OmniShotCut Preview historical archive
  frames/<video>.npy                            48x27 RGB uint8 frame caches (AutoShotMain/optimized_run/frame_cache)
"""
import hashlib, io, json, os, pickle
from pathlib import Path
import numpy as np

# SHA-256 of the exact files the frozen eleven-mode benchmark was built from
# (provenance_manifest.json: original_detector_prediction_archive_sha256) plus the files used here.
EXPECTED_SHA256 = {
    "drive/autoshot_results_optimized.json": "96273e34f8831d50a28a4e5d4def7bd5c00862765f0f21b92c2d190825d7dc4a",
    "drive/omni_preview_results.json": "69c40524cc81701d48819f9f911b5a969a7feac1e7cbca3cab06e5fd79dfe79a",
    "drive/omni_v15_results.json": "fa95542ab95ded31d114fc5b1d2fe938363295e14dee4c3f2bbaea6ca1643ac9",
    "drive/gt_scenes_dict_baseline_v2.pickle": "f26b4aec63d5df78b56619592342a024ba901f446fb46b4cc99cb700b8cf707a",
    "drive/autoshot_probs_SHOT.npz": "98a9f4893bff2d686cb27e78052ceeda323370dbd8f59dbf2c3f815bfb28931f",
}
# Byte-identical source MP4s found by the original source audit (same frames, same GT). They must
# always share a fold / bootstrap group, otherwise a model can be tested on a copy of a training video.
EXACT_DUPLICATE_GROUPS = [("29015928124", "29021603968")]


def root():
    r = os.environ.get("SBD_RESEARCH_DATA")
    if not r:
        raise RuntimeError("Set SBD_RESEARCH_DATA to the read-only SHOT200 research data directory")
    return Path(r)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def verify_inputs():
    out = {}
    for rel, want in EXPECTED_SHA256.items():
        got = sha256(root() / rel)
        if got != want:
            raise RuntimeError(f"{rel}: SHA-256 {got} differs from the frozen input {want}")
        out[rel] = got
    return out


class _NumpyOnlyUnpickler(pickle.Unpickler):
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
               ("numpy._core.multiarray", "scalar"), ("builtins", "dict"), ("builtins", "list")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a data pickle")


def load_gt():
    with open(root() / "drive/gt_scenes_dict_baseline_v2.pickle", "rb") as f:
        gt = _NumpyOnlyUnpickler(f).load()
    return {str(k): np.asarray(v).reshape(-1, 2).astype(np.int64) for k, v in gt.items()}


def load_autoshot_probs():
    d = np.load(root() / "drive/autoshot_probs_SHOT.npz", allow_pickle=False)
    return {k: d[k].astype(np.float32) for k in d.files}


def load_omni(which="v15"):
    name = {"v15": "omni_v15_results.json", "preview": "omni_preview_results.json"}[which]
    return json.load(open(root() / "drive" / name))


def has_frames(vid):
    return (root() / "frames" / f"{vid}.npy").is_file()


def load_frames(vid, mmap=True):
    a = np.load(root() / "frames" / f"{vid}.npy", allow_pickle=False, mmap_mode="r" if mmap else None)
    if a.dtype != np.uint8 or a.ndim != 4 or a.shape[1:] != (27, 48, 3):
        raise ValueError(f"{vid}: unexpected frame cache {a.dtype} {a.shape}")
    return a


def video_groups(vids, extra_groups=()):
    """{video: group id}; exact duplicates (and any extra near-duplicate groups) share one id."""
    g = {v: v for v in vids}
    for grp in list(EXACT_DUPLICATE_GROUPS) + list(extra_groups):
        members = [v for v in grp if v in g]
        for v in members:
            g[v] = min(members)
    return g


def n_frames(gt_scenes):
    return int(gt_scenes[-1, 1]) + 1
