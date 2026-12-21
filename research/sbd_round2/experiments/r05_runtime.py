"""R05 (X7): CPU time and memory of every Round 2 component, measured alone on this machine (no other job running).

Each component runs in its own child process on a fixed subset of videos (every 16th of the 191, sorted; the slow
single-thread and three-seed PERSIST runs use every 48th), so its peak resident memory is its own. Reported per 1,000
frames (per-frame signals and PERSIST) or per 1,000 candidates (features, verifier prediction). AutoShot and
OmniShotCut themselves are not run here (their outputs are inputs to this study and need a GPU/Windows setup).

  python experiments/r05_runtime.py            # runs all workers and writes results/r05_runtime.json
"""
import json, os, platform, resource, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r2lab import common, paths

WORKERS = [("persist_crop_4threads", dict(threads=4)), ("persist_crop_1thread", dict(threads=1)),
           ("persist_ensemble_4threads", dict(threads=4)),
           ("flow", dict(threads=1)), ("gradual", dict(threads=1)), ("b3_features", dict(threads=1)),
           ("verifier_predict", dict(threads=4))]


def subset(small=False):
    """Every 16th of the 191 videos (12 videos); the slow single-thread and ensemble runs use every 48th (4 videos)."""
    return common.video_list()[::48 if small else 16]


def worker(name, threads):
    import torch
    torch.set_num_threads(threads)
    import cv2; cv2.setNumThreads(threads)
    from r2lab import flow, gradual, persist_scores as PS, tables
    from sbdlab import data, legacy, paths as p1
    vids = subset(small=name in ("persist_crop_1thread", "persist_ensemble_4threads"))
    frames = {v: data.load_frames(v, mmap=False) for v in vids}
    nfr = sum(len(f) for f in frames.values()); out = dict(videos=len(vids), frames=nfr, threads=threads)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if name.startswith("persist"):
        t0 = time.perf_counter(); det = PS.load(paths.PERSIST_MODEL, "ensemble" in name, threads); out["load_s"] = time.perf_counter() - t0
        out["parameters"] = int(sum(p.numel() for p in det.model.parameters())) if hasattr(det, "model") else None
        PS.run_video(det, frames[vids[0]][:128], "crop")   # warm-up
        t0 = time.perf_counter()
        for v in vids:
            PS.run_video(det, frames[v], "crop")
        sec = time.perf_counter() - t0
        out.update(seconds=sec, ms_per_1000_frames=1e6 * sec / nfr, fps=nfr / sec)
    elif name == "flow":
        t0 = time.perf_counter(); G = {v: flow.grey(f) for v, f in frames.items()}; sig = {v: flow.signals(G[v]) for v in vids}
        sec = time.perf_counter() - t0
        T = tables.build(); ab = {v: T["B"][v]["ab"] for v in vids}; nc = sum(len(x) for x in ab.values())
        t1 = time.perf_counter()
        for v in vids:
            flow.table(frames[v], ab[v], G[v], sig[v])
        sec2 = time.perf_counter() - t1
        out.update(signal_seconds=sec, ms_per_1000_frames=1e6 * sec / nfr, candidates=nc, feature_seconds=sec2,
                   ms_per_1000_candidates=1e6 * sec2 / max(nc, 1))
    elif name == "gradual":
        G = {v: flow.grey(f) for v, f in frames.items()}; fsig = {v: flow.signals(G[v]) for v in vids}
        t0 = time.perf_counter(); sig = {v: gradual.signals(frames[v], G[v]) for v in vids}; sec = time.perf_counter() - t0
        t1 = time.perf_counter(); [gradual.gradual_candidates(sig[v]["H"]) for v in vids]; sec_c = time.perf_counter() - t1
        T = tables.build(); ab = {v: T["B"][v]["ab"] for v in vids}; nc = sum(len(x) for x in ab.values())
        t2 = time.perf_counter()
        for v in vids:
            gradual.table(sig[v], fsig[v]["res"], ab[v])
        sec2 = time.perf_counter() - t2
        out.update(signal_seconds=sec, ms_per_1000_frames=1e6 * sec / nfr, candidate_search_ms_per_1000_frames=1e6 * sec_c / nfr,
                   candidates=nc, feature_seconds=sec2, ms_per_1000_candidates=1e6 * sec2 / max(nc, 1),
                   note="gradual features also need the flow signals (residual ratio); see the flow row")
    elif name == "b3_features":
        V1, V3, VO, _ = legacy.modules(); sbdv, TR = p1.import_sbdv2()
        eng = sbdv.Model(str(p1.SHIPPED_GENERIC_MODEL), lib=p1.sbdv2_lib())
        T = tables.build(); ab = {v: T["B"][v]["ab"] for v in vids}; nc = sum(len(x) for x in ab.values())
        t0 = time.perf_counter()
        for v in vids:
            V3.frame_signals(frames[v].astype(np.float32) / 255.0, np.zeros(len(frames[v]), np.float32))
        sec_r = time.perf_counter() - t0
        t1 = time.perf_counter()
        for v in vids:
            if len(ab[v]):
                eng.features(frames[v], cuts=[tuple(map(int, x)) for x in ab[v]], lenient=True)
        sec_c = time.perf_counter() - t1
        out.update(rescue_signal_ms_per_1000_frames=1e6 * sec_r / nfr, candidates=nc, sbdv2_feature_seconds=sec_c,
                   sbdv2_ms_per_1000_candidates=1e6 * sec_c / max(nc, 1), sbdv2_ms_per_1000_frames=1e6 * sec_c / nfr)
    elif name == "verifier_predict":
        from sklearn.base import clone
        T = tables.build(); tables.add_persist(T, "crop_seed11")
        X = np.concatenate([np.concatenate([T["B"][v][k] for k in ("X_cpp", "X_p", "X_flags", "X_ps_crop_seed11", "X_fl", "X_gr")], 1)
                            for v in common.video_list() if len(T["B"][v]["ab"])])
        y = np.concatenate([T["B"][v]["y_event"] for v in common.video_list() if len(T["B"][v]["ab"])])
        res = {}
        for nm, cols in (("B3 (46 features)", slice(0, 46)), ("B3-all (79 features)", slice(None))):
            m = clone(common.b3_learner()).fit(X[:, cols], y)
            t0 = time.perf_counter()
            for _ in range(20):
                m.predict_proba(X[:, cols])
            sec = (time.perf_counter() - t0) / 20
            res[nm] = dict(candidates=len(X), ms_per_1000_candidates=1e6 * sec / len(X))
        out["predict"] = res
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    out["rss_before_component_mb"] = rss0
    print("RESULT " + json.dumps(out))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        return worker(sys.argv[2], int(sys.argv[3]))
    common.check_frozen()
    res = dict(machine=dict(platform=platform.platform(), python=platform.python_version(), cpus=os.cpu_count(),
                            cpu_model=next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), None)),
               subset_videos=len(subset()), small_subset_videos=len(subset(True)), components={})
    for name, kw in WORKERS:
        if name == "persist_ensemble_4threads" and not (paths.PERSIST_MODEL / "seed1" / "model.safetensors").is_file():
            continue
        env = dict(os.environ, OMP_NUM_THREADS=str(kw["threads"]), MKL_NUM_THREADS=str(kw["threads"]))
        p = subprocess.run([sys.executable, __file__, "--worker", name, str(kw["threads"])], capture_output=True, text=True, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if p.returncode or not line:
            res["components"][name] = dict(error=p.stderr[-2000:]); print(name, "FAILED", p.stderr[-500:]); continue
        res["components"][name] = json.loads(line[-1][7:]); print(name, res["components"][name], flush=True)
    sizes = {"persist model.safetensors (seed 11)": paths.PERSIST_MODEL / "model.safetensors",
             "frozen B3 verifier (joblib)": paths.FROZEN_B3}
    res["artifact_bytes"] = {k: p.stat().st_size for k, p in sizes.items() if p.is_file()}
    common.write_json("r05_runtime.json", res)
    common.check_frozen()


if __name__ == "__main__":
    main()
