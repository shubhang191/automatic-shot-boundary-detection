"""The steps of the notebooks, so that their cells stay short. All outputs go to MyDrive/SBD_StartEnd_Study."""
import json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import se_metrics as M
import se_spans as P
from se_data import AUTOSHOT, B3X6, MIN_GRADUAL, OMNI, OUT_NAME, S, cross, load_scenes, save_scenes, shot200, xd_env

EVAL = "SBD_CrossDataset_Eval"


def load_all(mydrive, transvlm, scratch="/content/se_scratch", frames=True, names=("shot200", "rai", "bbc")):
    """{name: Dataset}. SHOT200 inputs are copied and hash-checked, RAI and BBC come from the caches of the earlier runs."""
    import xd_colab
    D = {}
    if "shot200" in names: xd_colab.stage_shot200(mydrive, "/content/shot200", frames=frames); D["shot200"] = shot200(transvlm, need_frames=frames)
    for n in ("rai", "bbc"):
        if n in names: D[n] = cross(n, Path(mydrive) / EVAL / n.upper(), transvlm, scratch, need_frames=frames)
    for n, d in D.items(): print(f"{n}: {len(d.vids)} videos, {sum(len(d.gt[v]) - 1 for v in d.vids)} official transitions, {sum(b - a - 1 >= MIN_GRADUAL for v in d.vids for a, b in P.cuts_of(d.gt[v]))} graduals of {MIN_GRADUAL}+ frames")
    return D


def out_dir(mydrive, *sub):
    p = Path(mydrive).joinpath(OUT_NAME, *sub); p.mkdir(parents=True, exist_ok=True); return p


# ---------------------------------------------------------------- notebook 01
def heads(D, detector, folder):
    """{dataset: {video: many_hot}}. The one-frame output is compared with the stored one of the earlier runs."""
    import se_autoshot as A
    H = {}
    for name, ds in D.items():
        t0, worst, H[name] = time.time(), 0.0, {}
        for v in ds.vids:
            f = ds.frames(v); p, q = A.cached_heads(detector, f, Path(folder) / name / f"{v}.npz"); H[name][v] = q
            old = ds.probs[v] if v in ds.probs else np.load(ds.bench.cache(v).path("autoshot_probs.npy")); m = min(len(p), len(old)); worst = max(worst, float(np.abs(p[:m] - old[:m]).max()))
            if name == "bbc": print(f"  {v} done, {time.time() - t0:.0f} s", flush=True)
        print(f"{name}: both outputs ready ({time.time() - t0:.0f} s); largest difference to the stored one-frame output {worst:.4f}", flush=True)
        if worst > .1: raise RuntimeError("AutoShot does not reproduce its stored output here")
    return H


def length(ds, v, scenes): return max(ds.n(v), int(scenes[-1][1]) + 1)


def respan_all(ds, base, new):
    """{video: scenes}; new(video, cuts) returns the new spans."""
    out = {}
    for v in ds.vids: sc = ds.pred[v][base]; c = P.cuts_of(sc); out[v] = P.respan(c, new(v, c), length(ds, v, sc)) if c else sc
    return out


def choose(ds, base, spans_at, grid, vids=None):
    """The setting t of spans_at(v, cuts, t) with the best balanced score on SHOT200 (see se_metrics.balanced)."""
    d = ds.subset(vids or ds.vids); gt = {v: d.gt[v] for v in d.vids}; r = {t: M.balanced(M.events(gt, respan_all(d, base, lambda v, c: spans_at(v, c, t)))) for t in grid}
    return max(r, key=r.get), r


def out_of_fold(ds, base, spans_at, grid, k=5, seed=1000):
    """SHOT200 spans where each video uses a setting that was chosen on the other source groups."""
    from sbdlab import stats
    f = stats.group_folds({v: ds.group[v] for v in ds.vids}, k, seed=seed); out, used = {}, []
    for i in sorted(set(f.values())):
        t, _ = choose(ds, base, spans_at, grid, [v for v in ds.vids if f[v] != i]); used.append(t); out.update(respan_all(ds.subset([v for v in ds.vids if f[v] == i]), base, lambda v, c: spans_at(v, c, t)))
    return out, used


def span_methods(D, H):
    """All training-free span methods. Decisions are AutoShot's; two methods are repeated on OmniShotCut's decisions. The one
    setting of each method is chosen on SHOT200 and then used unchanged on RAI and BBC."""
    names = {"low": "AutoShot, lower threshold", "many": "AutoShot, many-hot output", "ramp": "AutoShot, ramp fit", "many_omni": "OmniShotCut cuts, many-hot output", "ramp_omni": "OmniShotCut cuts, ramp fit"}
    base = {k: OMNI if k.endswith("omni") else AUTOSHOT for k in names}; info, R = {}, {}
    for n in sorted(D, key=lambda n: n != "shot200"):                       # SHOT200 first: it sets the thresholds
        ds, t0 = D[n], time.time(); one = ds.probs if ds.probs else {v: np.load(ds.bench.cache(v).path("autoshot_probs.npy")) for v in ds.vids}; fits = {}
        for v in ds.vids:
            f = ds.frames(v); m = len(f)
            for k in ("ramp", "ramp_omni"): fits[k, v] = P.ramp_fits(f, P.cuts_of(ds.pred[v][base[k]]), m)
        at = {"low": lambda v, c, t: P.run_span(c, one[v], t), "many": lambda v, c, t: P.run_span(c, H[n][v], t), "ramp": lambda v, c, t: P.ramp_span(c, fits["ramp", v], t)}
        at.update(many_omni=at["many"], ramp_omni=lambda v, c, t: P.ramp_span(c, fits["ramp_omni", v], t)); r = {"AutoShot own span": {v: ds.pred[v][AUTOSHOT] for v in ds.vids}}
        r["AutoShot, OmniShotCut span (fusion)"] = respan_all(ds, AUTOSHOT, lambda v, c: P.fusion(c, P.cuts_of(ds.pred[v][OMNI])))
        for k, label in names.items():
            if n == "shot200":
                grid = P.GAINS if k.startswith("ramp") else P.GRID; best, curve = choose(ds, base[k], at[k], grid); r[label], used = out_of_fold(ds, base[k], at[k], grid); info[k] = dict(method=label, setting=best, curve=curve, fold_settings=used)
            else: r[label] = respan_all(ds, base[k], lambda v, c: at[k](v, c, info[k]["setting"]))
        r["OmniShotCut own cuts and span"] = {v: ds.pred[v][OMNI] for v in ds.vids}
        if B3X6 in ds.pred[ds.vids[0]]: r["AutoShot + B3 + X6 (earlier work)"] = {v: ds.pred[v][B3X6] for v in ds.vids}
        r["TransVLM labels (another set of human labels)"] = {v: ds.tv[v] for v in ds.vids}; R[n] = r; print(f"{n}: {len(r)} methods, {time.time() - t0:.0f} s", flush=True)
    return R, info


SIMPLE = ("AutoShot, many-hot output", "AutoShot, OmniShotCut span (fusion)", "AutoShot, ramp fit", "AutoShot, lower threshold")


def strongest_simple(D, R):
    """The training-free method on AutoShot's cuts that a trained model has to beat: best balanced score on SHOT200, so a method
    that simply stretches every hard cut is not chosen."""
    ds = D["shot200"]; gt = {v: ds.gt[v] for v in ds.vids}; s = {m: M.balanced(M.events(gt, R["shot200"][m])) for m in SIMPLE}; return max(s, key=s.get), s


def report(D, R, folder, prefix, ref=None, only=None):
    """Prints and saves the tables of one notebook. Returns {dataset: {table name: DataFrame}}."""
    out = {}
    for n, ds in D.items():
        gt = {v: ds.gt[v] for v in ds.vids}; r = {m: s for m, s in R[n].items() if only is None or m in only}; T = dict(main=M.table(gt, r, ds.group), by_length=M.by_length(gt, r))
        if ref: T["against_reference"] = pd.DataFrame({m: M.bootstrap_diff(gt, s, R[n][ref], ds.group) for m, s in r.items() if m != ref}).T
        out[n] = T
        for k, d in T.items(): d.to_csv(Path(folder) / f"{prefix}_{n}_{k}.csv")
    return out


# ---------------------------------------------------------------- notebook 02
def wanted_frames(groups, items, n_of):
    import se_sheets
    W = {}
    for ev in groups.values():
        for e in ev: W.setdefault((e["ds"], e["v"]), set()).update(se_sheets.columns(e, n_of(e["ds"], e["v"])))
    for i in items: W.setdefault((i["ds"], i["v"]), set()).update(range(i["lo"], i["hi"] + 1))
    return W


def collect(D, W, video_of, folder):
    """Pictures of all wanted frames, one saved file per video, so an interrupted run continues. video_of(ds, v) returns
    (path, delete afterwards)."""
    import se_media as MD
    out = {}
    for (n, v), want in sorted(W.items()):
        f = Path(folder) / f"{n}_{v}.npz"; t0 = time.time()
        if f.is_file():
            p = MD.load_pics(f)
            if want <= set(p): out[(n, v)] = p; print(f"{n} {v}: already saved"); continue
        path, temporary = video_of(n, v); p = MD.pick_frames(path, want); line = MD.check_numbering(p, D[n].frames(v)); MD.save_pics(f, p); out[(n, v)] = p
        if temporary: Path(path).unlink(missing_ok=True)
        if n == "bbc": D[n].bench.release_local(v)
        print(f"{n} {v}: {len(p)} pictures, {time.time() - t0:.0f} s, difference to the cached frames by shift {line}", flush=True)
    return out


def rai_videos(cache, scratch):
    """{video id: path} from the official package (downloaded once per session)."""
    import xd_labels as LB, xd_media as MD
    src = Path(scratch) / "rai_source"; src.mkdir(parents=True, exist_ok=True)
    if not (src / ".complete").is_file(): MD.extract_rai(MD.rai_archive(cache, scratch), src); (src / ".complete").touch()
    return {v: src / f"{k}.mp4" for v, k in LB.RAI_ARCHIVE_ID.items()}


# ---------------------------------------------------------------- notebook 03
def decision(rows, f1_loss=0.002, sharp=0.95):
    """The rule written down before the run. rows: per dataset dict(low=..., F1=..., F1_ref=..., hard_kept_sharp=...)."""
    why = []
    for n, r in rows.items():
        if not r["low"] > 0: why.append(f"{n}: the 95% interval of the IoU gain starts at {r['low']:+.3f}, not above 0")
        if r["F1"] < r["F1_ref"] - f1_loss: why.append(f"{n}: F1 falls from {r['F1_ref']:.4f} to {r['F1']:.4f}")
        if r["hard_kept_sharp"] < sharp: why.append(f"{n}: only {r['hard_kept_sharp']:.1%} of the hard cuts stay sharp")
    return ("GO" if not why else "NO-GO"), why
