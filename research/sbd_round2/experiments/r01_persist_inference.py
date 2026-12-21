"""R01: run PERSIST v1.2.0 once over the 191 SHOT200 videos that have frame caches and store its per-frame outputs.

No score, label or metric is computed here: this step only produces model outputs (probabilities and the four TRCS
persistence gates) so that every later experiment reads the same numbers. Outputs go to $SBD_CACHE/round2/persist/
(outside the repository); results/r01_persist_<variant>_<model>.json records the model hashes, software, timing and a
SHA-256 manifest of the outputs.

  python experiments/r01_persist_inference.py --variant crop            # primary input variant (seed-11 model)
  python experiments/r01_persist_inference.py --variant full            # sensitivity variant
  python experiments/r01_persist_inference.py --variant crop --ensemble # optional: three-seed ensemble

To use the few CPU cores better, the work can be split into shards that run side by side, one thread each:
  python experiments/r01_persist_inference.py --variant crop --threads 1 --shard 0/4   # ... and 1/4, 2/4, 3/4
Shards only write per-video outputs and their own timing file; a final run without --shard (which then has nothing to
compute) checks the outputs and writes the results JSON. Timings from concurrent shards are throughput figures under
contention, not the runtime measurement of the report (that is r05, run alone).
"""
import argparse, hashlib, json, os, platform, resource, sys, time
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
    ap.add_argument("--shard", default=None, help="K/N: process only shard K of N (balanced by frame count)")
    a = ap.parse_args()
    tag = f"{a.variant}_{'ensemble' if a.ensemble else 'seed11'}"
    out = paths.cache_dir("persist", tag)
    tdir = out / "_timing"; tdir.mkdir(exist_ok=True)
    import torch, persist_sbd, cv2
    t_load = time.perf_counter(); det = PS.load(paths.PERSIST_MODEL, a.ensemble, a.threads); t_load = time.perf_counter() - t_load
    rss_after_load_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    vids = [v for v in sorted(data.load_gt()) if data.has_frames(v)]
    todo = vids
    if a.shard:
        k, n = map(int, a.shard.split("/"))
        todo = shard_of(vids, k, n)
    timing = []
    for i, v in enumerate(todo):
        f = out / f"{v}.npz"
        if f.is_file():
            continue
        fr = data.load_frames(v, mmap=False)
        t0 = time.perf_counter(); r = PS.run_video(det, fr, a.variant); dt = time.perf_counter() - t0
        tmp = out / f".{v}.partial"
        with open(tmp, "wb") as fh:
            np.savez(fh, **r)
        os.replace(tmp, f)   # atomic: an interrupted run never leaves a truncated output behind
        timing.append(dict(video=v, frames=len(fr), seconds=round(dt, 3), threads=a.threads, shard=a.shard))
        if i % 10 == 0:
            print(tag, a.shard or "", i, v, len(fr), f"{len(fr) / dt:.1f} fps", flush=True)
    if a.shard:
        name = a.shard.replace("/", "of")
        prev_t = json.load(open(tdir / f"{name}.json")) if (tdir / f"{name}.json").is_file() else []
        json.dump(prev_t + timing, open(tdir / f"{name}.json", "w"), indent=0)
        print("shard", a.shard, "done:", len(timing), "videos computed", flush=True)
        return
    files = sorted(out.glob("*.npz"))
    assert len(files) == len(vids), (len(files), len(vids))
    model_files = sorted(p for p in paths.PERSIST_MODEL.rglob("*") if p.is_file())
    if not a.ensemble:
        model_files = [p for p in model_files if p.parent == paths.PERSIST_MODEL]
    prev = paths.RESULTS / f"r01_persist_{tag}.json"
    old = json.load(open(prev)) if prev.is_file() else {}
    shard_timing = [t for q in sorted(tdir.glob("*.json")) for t in json.load(open(q))]
    if not timing:   # nothing new was computed (all outputs existed): keep the timing of the runs that made them
        timing = shard_timing or old.get("timing_this_run", [])
    meta = dict(variant=a.variant, model="ensemble (seeds 11, 1, 21)" if a.ensemble else "seed 11 (persist_sbd default)",
                persist_sbd=persist_sbd.__version__, torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__,
                python=platform.python_version(), cpu_threads=sorted({t.get("threads", a.threads) for t in timing}) or [a.threads],
                concurrent_shards=sorted({t["shard"] for t in timing if t.get("shard")}),
                timing_note=("throughput of concurrent single-thread shards (contended); see r05 for the runtime measurement"
                             if any(t.get("shard") for t in timing) else "single process"),
                batch_size=2, edges="full",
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


def shard_of(vids, k, n):
    """Deterministic split of all videos into n shards of similar total frame count (longest first, greedy)."""
    sizes = {v: data.load_frames(v, mmap=True).shape[0] for v in vids}
    loads, parts = [0] * n, [[] for _ in range(n)]
    for v in sorted(vids, key=lambda v: (-sizes[v], v)):
        j = loads.index(min(loads)); parts[j].append(v); loads[j] += sizes[v]
    return sorted(parts[k])


if __name__ == "__main__":
    main()
