"""R01: run PERSIST v1.2.0 once over the 191 SHOT200 videos that have frame caches and store its per-frame outputs.

No score, label or metric is computed here: this step only produces model outputs (probabilities and the four TRCS
persistence gates) so that every later experiment reads the same numbers. Outputs go to $SBD_CACHE/round2/persist/
(outside the repository); results/r01_persist_<variant>_<model>.json records the model hashes, software, timing and a
SHA-256 manifest of the outputs.

  python experiments/r01_persist_inference.py --variant crop            # primary input variant (seed-11 model)
  python experiments/r01_persist_inference.py --variant full            # sensitivity variant
  python experiments/r01_persist_inference.py --variant crop --ensemble # optional: three-seed ensemble
"""
import argparse, hashlib, json, platform, resource, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r2lab import paths, persist_scores as PS
from sbdlab import data


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["crop", "full"], default="crop")
    ap.add_argument("--ensemble", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    tag = f"{a.variant}_{'ensemble' if a.ensemble else 'seed11'}"
    out = paths.cache_dir("persist", tag)
    import torch, persist_sbd, cv2
    t_load = time.perf_counter(); det = PS.load(paths.PERSIST_MODEL, a.ensemble, a.threads); t_load = time.perf_counter() - t_load
    rss_after_load_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    vids = [v for v in sorted(data.load_gt()) if data.has_frames(v)]
    timing = []
    for i, v in enumerate(vids):
        f = out / f"{v}.npz"
        if f.is_file():
            continue
        fr = data.load_frames(v, mmap=False)
        t0 = time.perf_counter(); r = PS.run_video(det, fr, a.variant); dt = time.perf_counter() - t0
        np.savez(f, **r)
        timing.append(dict(video=v, frames=len(fr), seconds=round(dt, 3)))
        if i % 10 == 0:
            print(tag, i, v, len(fr), f"{len(fr) / dt:.1f} fps", flush=True)
    files = sorted(out.glob("*.npz"))
    assert len(files) == len(vids), (len(files), len(vids))
    model_files = sorted(p for p in paths.PERSIST_MODEL.rglob("*") if p.is_file())
    if not a.ensemble:
        model_files = [p for p in model_files if p.parent == paths.PERSIST_MODEL]
    prev = paths.RESULTS / f"r01_persist_{tag}.json"
    old = json.load(open(prev)) if prev.is_file() else {}
    if not timing:   # nothing new was computed (all outputs existed): keep the timing of the run that made them
        timing = old.get("timing_this_run", [])
    meta = dict(variant=a.variant, model="ensemble (seeds 11, 1, 21)" if a.ensemble else "seed 11 (persist_sbd default)",
                persist_sbd=persist_sbd.__version__, torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__,
                python=platform.python_version(), cpu_threads=a.threads, batch_size=2, edges="full",
                windows=dict(clip_len=PS.CLIP_LEN, stride=PS.STRIDE, keep=PS.KEEP),
                model_sha256={str(p.relative_to(paths.PERSIST_MODEL)): sha256(p) for p in model_files},
                parameters=int(sum(p.numel() for p in det.model.parameters())),
                videos=len(vids), frames=int(sum(np.load(f)["probs"].shape[0] for f in files)),
                model_load_s=round(t_load, 2), peak_rss_mb_after_load=round(rss_after_load_mb, 1),
                peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                timing_this_run=timing,
                output_sha256={f.name: sha256(f) for f in files})
    if timing:
        fr_n = sum(t["frames"] for t in timing); sec = sum(t["seconds"] for t in timing)
        meta.update(timed_frames=fr_n, timed_seconds=round(sec, 1), frames_per_second=round(fr_n / sec, 1),
                    ms_per_1000_frames=round(1e6 * sec / fr_n, 1))
    paths.RESULTS.mkdir(exist_ok=True)
    json.dump(meta, open(prev, "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("output_sha256", "timing_this_run")}, indent=1))


if __name__ == "__main__":
    main()
