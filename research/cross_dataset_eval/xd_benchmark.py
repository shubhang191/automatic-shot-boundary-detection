"""Resumable per-video caching, prediction and reporting for one dataset (RAI or BBC).

Drive layout under <cache>/ (nothing is written to the repository):
  videos/<id>/frames48.npy, autoshot_probs.npy, omni_v15.json, tinycut_probs.npy   each with a <name>.meta.json sidecar
  videos/<id>/predictions.json      all configurations, tied to the hashes of the frozen artifacts and the helper code
  results/                          CSV, JSON and LaTeX tables
A stage is skipped only when its file has the size and SHA-256 written in its sidecar.
"""
import gc, json, os, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import xd_env
import xd_labels as LB
import xd_longvideo as LV
import xd_media as MD
import xd_methods as ME
import xd_metrics as MT
from sbdlab import scoring

BASE_FILES = ("frames48.npy", "autoshot_probs.npy", "omni_v15.json", "tinycut_probs.npy")


class Cache:
    def __init__(self, folder):
        self.dir = Path(folder); self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name): return self.dir / name

    def meta(self, name):
        """The sidecar if the file is complete, else None. The hash is checked once per process."""
        p, m = self.path(name), self.path(name + ".meta.json")
        if not (p.is_file() and m.is_file()):
            return None
        d = json.loads(m.read_text()); key = (str(p), d["sha256"])
        if p.stat().st_size != d["bytes"]:
            return None
        if key not in _HASHED:
            if xd_env.sha256(p) != d["sha256"]:
                return None
            _HASHED.add(key)
        return d

    def put(self, name, write, **meta):
        """write(path) creates the file; it becomes visible only when it is complete."""
        p = self.path(name); self.path(name + ".meta.json").unlink(missing_ok=True); tmp = self.path("part_" + name); write(tmp); os.replace(tmp, p)
        d = dict(bytes=p.stat().st_size, sha256=xd_env.sha256(p), **meta); _HASHED.add((str(p), d["sha256"]))
        xd_env.write_json(self.path(name + ".meta.json"), d)
        return d


_HASHED = set()


class Benchmark:
    def __init__(self, dataset, cache, transvlm_root, scratch=None, autoshot_ckpt=None, omni_ckpt=None, x6_path=None):
        if dataset not in ("rai", "bbc"):
            raise ValueError("this harness only knows the two public benchmarks 'rai' and 'bbc'")
        self.dataset, self.root = dataset, Path(cache); self.scratch = Path(scratch or xd_env.scratch()) / dataset
        self.scratch.mkdir(parents=True, exist_ok=True); self.root.mkdir(parents=True, exist_ok=True)
        self.tv_segs, self.tv_videos = LB.load_transvlm(dataset, transvlm_root)
        self.vids = sorted(self.tv_videos, key=lambda v: int(v.split("_")[-1]))
        self.ckpt = dict(autoshot=autoshot_ckpt, omni=omni_ckpt); self.x6_path = x6_path
        self.models, self._verifiers, self.gt, self.label_info, self.gates = {}, None, None, {}, {}

    def cache(self, v): return Cache(self.root / "videos" / v)

    def set_labels(self, gt, info):
        missing = set(self.vids) - set(gt)
        if missing:
            raise RuntimeError(f"no labels for {sorted(missing)}")
        for v in self.vids:
            n = self.tv_videos[v]["num_frames"]
            if not 0 <= n - 1 - int(gt[v][-1, 1]) <= 0.05 * n:
                raise RuntimeError(f"{v}: the last labelled frame {gt[v][-1, 1]} does not fit a video of {n} frames")
        self.gt, self.label_info = {v: gt[v] for v in self.vids}, info
        tv = {v: LB.scenes_from_transvlm(self.tv_segs[v], self.tv_videos[v]["num_frames"]) for v in self.vids}
        self.gates["transvlm_segments_not_usable_as_transitions"] = sum(d for _, d in tv.values())
        self.gates["label_agreement_transvlm_vs_official"] = a = LB.agreement(self.gt, {v: s for v, (s, _) in tv.items()})
        if a["F1"] < 0.7:
            raise RuntimeError(f"official and TransVLM labels agree only at F1 {a['F1']:.3f}: the label numbering is probably wrong")
        return pd.DataFrame([dict(video=v, **LB.kinds(self.gt[v]), frames=self.tv_videos[v]["num_frames"], last_label=int(self.gt[v][-1, 1])) for v in self.vids])

    # ------------------------------------------------------------ base detectors, once per video
    def missing(self, v):
        c = self.cache(v); return [f for f in BASE_FILES if c.meta(f) is None]

    def detector(self, name):
        """One detector in memory at a time."""
        import xd_detectors as D
        if name not in self.models:
            self.models.clear(); gc.collect()
            if D.torch.cuda.is_available(): D.torch.cuda.empty_cache()
            self.models[name] = {"autoshot": lambda: D.AutoShot(self.ckpt["autoshot"]), "omni": lambda: D.OmniV15(self.ckpt["omni"]), "tinycut": D.TinyCut}[name]()
        return self.models[name]

    def frames(self, v):
        """Memory map of the cached 48x27 frames, from a local copy (Drive is slow for random reads)."""
        c = self.cache(v); m = c.meta("frames48.npy"); loc = self.scratch / f"{v}_frames48.npy"
        if m is None:
            raise RuntimeError(f"{v}: frames are not cached yet")
        if not (loc.is_file() and loc.stat().st_size == m["bytes"]):
            tmp = loc.with_suffix(".part"); shutil.copyfile(c.path("frames48.npy"), tmp); os.replace(tmp, loc)
        return np.load(loc, mmap_mode="r", allow_pickle=False)

    def cache_frames(self, v, video):
        c = self.cache(v)
        if c.meta("frames48.npy") is None:
            raw = self.scratch / "raw48"
            with ME.Stage() as s: n, warn = MD.decode_raw(video, 48, 27, raw)
            want = int(self.tv_videos[v]["num_frames"])
            if n != want:
                raw.unlink(); raise RuntimeError(f"{v}: decoded {n} frames, expected {want}; labels would be misaligned. ffmpeg said: {warn}")
            c.put("frames48.npy", lambda p: _save_npy(p, MD.open_raw(raw, 48, 27)), frames=n, ffmpeg_messages=warn, stage=s.result)
            raw.unlink()

    def cache_autoshot(self, v):
        c = self.cache(v)
        if c.meta("autoshot_probs.npy") is None:
            det, F = self.detector("autoshot"), self.frames(v)
            with ME.Stage() as s: p = det.probs(F)
            c.put("autoshot_probs.npy", lambda q: _save_npy(q, p), checkpoint=xd_env.AUTOSHOT_CKPT_SHA256, device=det.dev, stage=s.result)

    def cache_tinycut(self, v):
        c = self.cache(v)
        if c.meta("tinycut_probs.npy") is None:
            det, F = self.detector("tinycut"), self.frames(v)
            with ME.Stage() as s: p = det.probs(F)
            c.put("tinycut_probs.npy", lambda q: _save_npy(q, p), device="cpu", stage=s.result)

    def cache_omni(self, v, video):
        c = self.cache(v)
        if c.meta("omni_v15.json") is None:
            det = self.detector("omni"); w, h = det.size; raw = self.scratch / "raw_omni"; n = int(self.tv_videos[v]["num_frames"])
            free = shutil.disk_usage(self.scratch).free
            if free < 1.1 * n * w * h * 3:
                raise RuntimeError(f"{v}: {n * w * h * 3 / 1e9:.1f} GB of scratch space needed for the {w}x{h} frames, {free / 1e9:.1f} GB free")
            with ME.Stage() as d: got, warn = MD.decode_raw(video, w, h, raw)
            if got != n:
                raw.unlink(); raise RuntimeError(f"{v}: OmniShotCut decode gave {got} frames, expected {n}: {warn}")
            with ME.Stage() as s: r = det.predict(MD.open_raw(raw, w, h))
            raw.unlink()
            c.put("omni_v15.json", lambda q: Path(q).write_text(json.dumps(r)), checkpoint=xd_env.OMNI_V15_CKPT_SHA256, input_size=[w, h], decode_stage=d.result, stage=s.result)

    def run_base(self, v, get_video):
        """Everything that needs the video file or a GPU. get_video() -> (path, delete_afterwards) is only called when a
        file that needs the video is missing."""
        miss = self.missing(v)
        if {"frames48.npy", "omni_v15.json"} & set(miss):
            path, temporary = get_video()
            self.cache_frames(v, path); self.cache_omni(v, path)
            if temporary: Path(path).unlink(missing_ok=True)
        self.cache_autoshot(v); self.cache_tinycut(v)
        left = self.missing(v)
        if left:
            raise RuntimeError(f"{v}: still missing {left}")
        return miss

    def release_local(self, v): (self.scratch / f"{v}_frames48.npy").unlink(missing_ok=True)

    # ------------------------------------------------------------ frozen configurations
    def verifiers(self):
        if self._verifiers is None: self._verifiers = ME.Verifiers(self.x6_path)
        return self._verifiers

    def base_signature(self, v):
        c = self.cache(v); m = {f: c.meta(f) for f in BASE_FILES}
        return None if any(x is None for x in m.values()) else "".join(m[f]["sha256"] for f in BASE_FILES)

    def predict(self, v):
        """All configurations for one video, recomputed when a base output, a frozen artifact or the helper code changed."""
        c = self.cache(v); V = self.verifiers(); base = self.base_signature(v)
        if base is None:
            raise RuntimeError(f"{v}: base-detector outputs are not complete")
        sig = V.signature() + base; m = c.meta("predictions.json")
        if m is None or m.get("signature") != sig:
            F = self.frames(v); om = json.loads(c.path("omni_v15.json").read_text())
            pr, tm, info = V.run(F, np.load(c.path("autoshot_probs.npy")), om, np.load(c.path("tinycut_probs.npy")))
            with ME.Stage() as s: d = LV.frame_diff(F)
            hist = LB.alignment({v: self.gt[v]}, {v: d})["histogram"]
            obj = dict(frames=len(F), scenes={k: x.tolist() for k, x in pr.items()}, timings=tm, b3=info, alignment_histogram=hist)
            c.put("predictions.json", lambda q: Path(q).write_text(json.dumps(obj)), signature=sig)
        d = json.loads(c.path("predictions.json").read_text())
        d["scenes"] = {k: np.array(x, np.int64).reshape(-1, 2) for k, x in d["scenes"].items()}
        return d

    # ------------------------------------------------------------ gates and report
    def check_alignment(self, P):
        h = {}
        for v in P:
            for k, x in P[v]["alignment_histogram"].items(): h[int(k)] = h.get(int(k), 0) + x
        tot = sum(h.values()); mode = max(h, key=h.get) if tot else None
        r = dict(hard_cuts=tot, histogram=dict(sorted(h.items())), modal_offset=mode, modal_share=h[mode] / tot if tot else 0.0)
        r["ok"] = mode == 0 and r["modal_share"] >= 0.5; self.gates["alignment"] = r
        if not r["ok"]:
            raise RuntimeError(f"labels and frames are not aligned, no scores were computed: {r}")
        return r

    def notes(self, vids):
        N = len(vids)
        t = [f"{N} videos are {N} independent units: intervals are wide and the smallest possible sign-flip p is {2 / 2 ** N:.4g}.",
             "Every weight and threshold is frozen from SHOT200; nothing was fitted or chosen on this dataset.",
             "The rescue step proposes at most 40 peaks per video and some features describe the whole video (length, cut density). Both were set on "
             "clips of about 1,000 frames, so they are far outside their training range on these long videos. They were kept frozen.",
             "X6 cannot change a keep or drop decision, but overlapping learned spans can make the scene builder skip a kept transition; see b3_details."]
        if self.dataset == "bbc":
            t.append("Reported separately because an older TriCut+BBC model was trained on episodes 1, 3-8 and validated on 9; only 2, 10 and 11 are clean for it. "
                     "The repository does not document the training videos of the shipped Clean TinyCut S, so exposure to BBC cannot be ruled out for configurations "
                     "10, 10b and 11 on the 11-episode table. No other evaluated component was trained on BBC by this project.")
        else:
            t.append("The training videos of the third-party detectors were not audited for RAI footage.")
        return t

    def report(self, P, vids, prefix, title):
        """Tables and files for a set of videos."""
        gt = {v: self.gt[v] for v in vids}; pr = {c: {v: P[v]["scenes"][c] for v in vids} for c, _, _ in ME.CONFIGS}
        frames = {v: P[v]["frames"] for v in vids}; meta = {v: {f: self.cache(v).meta(f) for f in BASE_FILES} for v in vids}
        st = [("Decode to 48x27", {v: meta[v]["frames48.npy"]["stage"] for v in vids}), ("AutoShot network", {v: meta[v]["autoshot_probs.npy"]["stage"] for v in vids}),
              ("OmniShotCut v1.5 decode", {v: meta[v]["omni_v15.json"]["decode_stage"] for v in vids}), ("OmniShotCut v1.5 network", {v: meta[v]["omni_v15.json"]["stage"] for v in vids}),
              ("TinyCut features and network", {v: meta[v]["tinycut_probs.npy"]["stage"] for v in vids})]
        lab = {"01": "Decoder", "02": "Decoder", "07": "Decoder", "10": "Decoder", "10b": "Decoder", "05": "Verifier (features + B3)", "06": "Span step only (13 features + X6)"}
        st += [(f"{lab.get(c.split('_')[0], 'Verifier')}: {ME.NAMES[c]}", {v: P[v]["timings"][c] for v in vids}) for c, _, _ in ME.CONFIGS]
        per = MT.per_video(gt, pr)
        T = dict(point=MT.point_table(gt, pr), paired=MT.paired_table(gt, pr), localisation=MT.localisation_table(gt, pr), x6_effect=MT.x6_effect(gt, pr),
                 transvlm=MT.transvlm_table(gt, self.tv_segs, self.tv_videos, pr), runtime=MT.runtime_table(st, frames),
                 per_video=pd.DataFrame([dict(config=c, method=ME.NAMES[c], video=v, TP=int(x[0]), FP=int(x[1]), FN=int(x[2]), F1=scoring.f1(x)) for c, d in per.items() for v, x in d.items()]),
                 b3_details=pd.DataFrame([dict(video=v, frames=frames[v], **P[v]["b3"]) for v in vids]))
        notes = self.notes(vids)
        files = MT.export(T, self.root / "results", prefix, title, dict(limitations=notes, gates=self.gates, labels=self.label_info, frozen=dict(
            b3=xd_env.FROZEN_B3_SHA256, x6=self.verifiers().x6_manifest["sha256"], sbdv2=xd_env.GENERIC_SBDM_SHA256, autoshot=xd_env.AUTOSHOT_CKPT_SHA256,
            omni_v15=xd_env.OMNI_V15_CKPT_SHA256, transvlm_commit=xd_env.TRANSVLM_COMMIT)))
        return T, notes, files


def _save_npy(path, arr):
    with open(path, "wb") as f: np.save(f, arr)
