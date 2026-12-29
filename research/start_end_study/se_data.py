"""Data access for the start/end study: SHOT200 (development), RAI and BBC (zero-shot), always from files that the earlier
Colab notebooks already saved. Nothing here writes into the repository.

Conventions are those of research/cross_dataset_eval: scenes are zero-based with inclusive ends; a transition (a, b) has
a = last frame of the old shot and b = first frame of the new shot, so a hard cut has b == a + 1.
"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
XD = HERE.parent / "cross_dataset_eval"
for p in (XD, HERE):
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import xd_env                       # noqa: E402  (sets the read-only import paths)
import xd_labels as LB              # noqa: E402
from sbdlab import data as D1, scoring as S      # noqa: E402
from r2lab import segments as SG    # noqa: E402

OUT_NAME = "SBD_StartEnd_Study"     # folder in MyDrive that receives every output of this study
AUTOSHOT, OMNI, TINY, B3X6 = "01_autoshot_raw", "07_omni15_raw", "10b_tinycut_close3", "06_autoshot_b3_x6"
LENGTH_BINS = [(1, 5), (6, 15), (16, 30), (31, 60), (61, 10 ** 6)]
MIN_GRADUAL = 6                     # the study is about graduals with at least this many frames between the two shots


def bin_name(n):
    lo, hi = next(b for b in LENGTH_BINS if b[0] <= n <= b[1])
    return f"{lo}-{hi}" if hi < 10 ** 6 else f"{lo}+"


class Dataset:
    """One dataset: .vids, .gt and .tv (official and TransVLM scenes), .pred[v][config] scenes, .group[v], .frames(v)."""
    def __init__(self, name, vids, gt, tv, pred, group, frames, probs=None, omni=None, length=None):
        self.name, self.vids, self.gt, self.tv, self.pred, self.group, self.frames = name, list(vids), gt, tv, pred, group, frames
        self.probs, self.omni, self._length, self.bench = probs or {}, omni or {}, length or {}, None      # bench: the cache of a cross-dataset run

    def n(self, v): return int(self._length.get(v, self.gt[v][-1][1] + 1))

    def subset(self, vids):
        d = Dataset(self.name, vids, self.gt, self.tv, self.pred, self.group, self.frames, self.probs, self.omni, self._length); d.bench = self.bench; return d


def shot200(transvlm_root, need_frames=True):
    """The 191 SHOT200 videos of the published study (needs xd_colab.stage_shot200 first)."""
    import shot200_tables as T
    from r2lab import common
    gt = D1.load_gt(); vids = [v for v in sorted(gt) if v not in T.EXCLUDED_9 and (D1.has_frames(v) or not need_frames)]
    segs, meta = LB.load_transvlm("autoshot_test", transvlm_root); key = {v: hashlib.sha256(f"{v}.mp4".encode()).hexdigest()[:16] for v in vids}
    probs, omni = D1.load_autoshot_probs(), D1.load_omni("v15"); pred, tv = {}, {}
    for v in vids:
        n = D1.n_frames(gt[v]); o = S.omni_to_gt_format(omni[v]["predicted_ranges"], omni[v]["intra_labels"])
        pred[v] = {AUTOSHOT: S.official_autoshot_scenes(probs[v], xd_env.AUTOSHOT_THR), OMNI: o if len(o) else np.array([[0, n - 1]])}
        tv[v] = SG.frames_from_time_segments(segs[key[v]], meta[key[v]]["fps"], n)
    om = {v: dict(ranges=omni[v]["predicted_ranges"], intra=omni[v]["intra_labels"], inter=omni[v]["inter_labels"]) for v in vids}
    return Dataset("shot200", vids, gt, tv, pred, common.source_groups(vids), lambda v: D1.load_frames(v), {v: probs[v] for v in vids}, om)


def cross(name, cache, transvlm_root, scratch, label_dir=None, need_frames=True):
    """RAI or BBC from the folder that notebook 02 or 03 of the cross-dataset evaluation filled. label_dir: the official
    shot files (RAI: <cache>/labels; BBC: downloaded from Zenodo)."""
    import xd_benchmark
    B = xd_benchmark.Benchmark(name, cache, transvlm_root, scratch=scratch)
    if label_dir is None:
        import xd_media
        label_dir = Path(cache) / "labels" if name == "rai" else xd_media.bbc_labels(scratch)
    gt, info = (LB.load_rai if name == "rai" else LB.load_bbc)(label_dir); B.set_labels(gt, info)
    pred, om, length = {}, {}, {}
    for v in B.vids:
        c = B.cache(v)
        for f in ("predictions.json", "omni_v15.json") + (("frames48.npy",) if need_frames else ()):
            if not c.path(f).is_file():
                raise FileNotFoundError(f"{c.path(f)} is missing: run the {name.upper()} notebook of research/cross_dataset_eval first")
        d = json.loads(c.path("predictions.json").read_text()); length[v] = int(d["frames"])
        pred[v] = {k: np.array(x, np.int64).reshape(-1, 2) for k, x in d["scenes"].items()}; om[v] = json.loads(c.path("omni_v15.json").read_text())
    tv = {v: LB.scenes_from_transvlm(B.tv_segs[v], length[v])[0] for v in B.vids}
    ds = Dataset(name, B.vids, B.gt, tv, pred, {v: v for v in B.vids}, B.frames, omni=om, length=length); ds.bench = B
    return ds


# ---------------------------------------------------------------- saved spans, shared by the notebooks
def save_scenes(path, by_method):
    """{method: {video: scenes}} as JSON."""
    return xd_env.write_json(path, {m: {v: np.asarray(s).tolist() for v, s in d.items()} for m, d in by_method.items()})


def load_scenes(path):
    return {m: {v: np.array(s, np.int64).reshape(-1, 2) for v, s in d.items()} for m, d in json.loads(Path(path).read_text()).items()}
