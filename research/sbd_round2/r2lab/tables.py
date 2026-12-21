"""Candidate tables for every Round 2 arm, built once and cached outside the repository ($SBD_CACHE/round2/).

Starts from the round-1 E04 tables (B3's candidates, C++ SBDV2 features, AutoShot score features, flags, labels), which
round-1 code builds unchanged, and adds per candidate: PERSIST features (both input variants), flow features and
gradual features (PERSIST features are added per input variant by add_persist). It also builds the union candidate sets of arms X2b (B3 + PERSIST runs), X2c (PERSIST runs + rescue
peaks) and X5b (B3 + gradual peaks) with the same merge, feature and label code."""
import time
import joblib
import numpy as np
from sbdlab import data, legacy, scoring, paths as p1
from . import candidates as C, flow, gradual, paths

VARIANTS = ("crop_seed11", "full_seed11")


def load_persist(variant, v):
    f = paths.CACHE2 / "persist" / variant / f"{v}.npz"
    if not f.is_file():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files}


def _cpp(eng, loc_ix, fr, ab):
    if not len(ab):
        return np.zeros((0, len(loc_ix)), np.float32)
    ab_, _, X, names = eng.features(fr, cuts=[tuple(map(int, x)) for x in ab], lenient=True)
    assert np.array_equal(np.asarray(ab_), np.asarray(ab)), "engine changed the candidate list"
    return X[:, loc_ix]


def build(force=False):
    path = paths.CACHE2 / "r2_tables.joblib"
    if path.is_file() and not force:
        return joblib.load(path)
    import e02_python_verifier_oof_audit as E2
    import e04_candidates_features_fusion as E4
    V1, V3, VO, _ = legacy.modules()
    sbdv, TR = p1.import_sbdv2()
    T2 = E2.build_tables(); A = E4.build(); vids = A["vids"]
    gt = data.load_gt(); P = data.load_autoshot_probs()
    eng = sbdv.Model(str(p1.SHIPPED_GENERIC_MODEL), lib=p1.sbdv2_lib()); loc_ix = None
    out = dict(vids=vids, B={}, BP={}, P={}, BG={}, omni={}, signals={}, timing=[])
    for i, v in enumerate(vids):
        fr = data.load_frames(v, mmap=False); n = len(fr); g = gt[v]
        if loc_ix is None:
            _, _, _, names = eng.features(fr, cuts=[(10, 11)], lenient=True); loc_ix = [names.index(f) for f in TR.FEATS_LOCAL]
        p = np.zeros(n, np.float32); m = min(n, len(P[v])); p[:m] = P[v][:m]
        tim = dict(video=v, frames=n)
        t0 = time.perf_counter(); G = flow.grey(fr); fsig = flow.signals(G); tim["flow_signals_s"] = time.perf_counter() - t0
        t0 = time.perf_counter(); gsig = gradual.signals(fr, G); tim["gradual_signals_s"] = time.perf_counter() - t0
        ps = load_persist("crop_seed11", v)          # the primary variant's runs define the PERSIST candidates
        assert ps is not None and len(ps["probs"]) == n, v

        def extras(ab, key):
            t0 = time.perf_counter(); Xf = flow.table(fr, ab, G, fsig)[0]; t1 = time.perf_counter()
            Xg = gradual.table(gsig, fsig["res"], ab); t2 = time.perf_counter()
            tim[f"{key}_flow_feats_s"] = t1 - t0; tim[f"{key}_grad_feats_s"] = t2 - t1; tim[f"{key}_candidates"] = len(ab)
            return dict(X_fl=Xf, X_gr=Xg)

        # B: B3's own candidates and features, exactly as round 1 built them
        b = A["B"][v]
        out["B"][v] = dict(n=n, ab=b["ab"], y=b["y"], y_event=b["y_event"], X_cpp=b["X_cpp"], X_p=b["X_p"], X_flags=b["X_flags"],
                           **extras(b["ab"], "B"))
        # the round-1 candidate lists, rebuilt with round-1 code (as in E04.build)
        base = set(scoring.bounds_of_scenes(scoring.official_autoshot_scenes(P[v])))
        asc = [dict(a=int(a), b=int(bb), kind="as_base" if (int(a), int(bb)) in base else "as_low", rank=0 if (int(a), int(bb)) in base else 2)
               for a, bb in T2["autoshot"][v]["ab"]]
        sig = V3.frame_signals(fr.astype(np.float32) / 255.0, np.zeros(n, np.float32))
        resc = [dict(a=r["a"], b=r["b"], kind="rescue", rank=3) for r in VO.rescue_candidates(sig, asc, 4.0, 0.05)]
        mc_b = C.merge(asc + resc)
        assert np.array_equal(np.array([(r["a"], r["b"]) for r in mc_b], int).reshape(-1, 2), b["ab"]), v
        assert np.array_equal(C.flags_table(mc_b, C.FLAGS), b["X_flags"]), v
        psr = C.detector_runs(ps["probs"], 0.5, 0.10, "ps")
        gc, D8 = gradual.gradual_candidates(gsig["H"])
        grd = [dict(a=a, b=bb, kind="grad", rank=C.RANK["grad"]) for a, bb in gc]
        resc_p = [dict(a=r["a"], b=r["b"], kind="rescue", rank=3) for r in VO.rescue_candidates(sig, psr, 4.0, 0.05)]
        for key, cl in (("BP", asc + resc + psr), ("P", psr + resc_p), ("BG", asc + resc + grd)):
            mc = C.merge(cl); ab = np.array([(r["a"], r["b"]) for r in mc], int).reshape(-1, 2)
            out[key][v] = dict(n=n, ab=ab, y=np.array([legacy.label(a, bb, g) for a, bb in ab], int), y_event=E4.event_aware(ab, g),
                               X_cpp=_cpp(eng, loc_ix, fr, ab), X_p=C.score_table(p, ab),
                               X_flags=C.flags_table(mc, C.FLAGS + list(C.EXTRA_KINDS.values())), **extras(ab, key))
        out["omni"][v] = dict(n=n, ab=T2["omni_v15"][v]["ab"])   # OmniShotCut v1.5 verifier candidates (round-1 E02)
        out["signals"][v] = dict(D8=D8, flow_mag=fsig["mag"], flow_res=fsig["res"], Y=gsig["Y"], S=gsig["S"], h=gsig["h"])
        out["timing"].append(tim)
        if i % 20 == 0:
            print("r2 tables", i, v, flush=True)
    joblib.dump(out, path)
    return out


def add_persist(T, variant):
    """Adds X_ps_<variant> (the 10 PERSIST features) to every candidate table; skipped when already present."""
    name = f"X_ps_{variant}"
    for key in ("B", "BP", "P", "BG", "omni"):
        for v, t in T[key].items():
            if name not in t:
                ps = load_persist(variant, v)
                assert ps is not None and len(ps["probs"]) == t["n"], (variant, v)
                t[name] = C.persist_table(ps, t["ab"])
    return T


def arm(T, key, parts, label="y_event"):
    """{video: dict(n, ab, y, X)} for cv.oof from the cached tables."""
    res = {}
    for v, t in T[key].items():
        X = np.concatenate([t[p] for p in parts], 1) if len(t["ab"]) else np.zeros((0, 1), np.float32)
        res[v] = dict(n=t["n"], ab=t["ab"], y=t[label], X=X)
    return res
