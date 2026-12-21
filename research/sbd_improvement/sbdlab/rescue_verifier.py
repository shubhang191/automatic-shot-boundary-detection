"""Research prototype "B3": AutoShot candidates + frame-difference rescue peaks, verified by a gradient-boosted classifier
on the C++ SBDV2 local features, six AutoShot score features and candidate-source flags (E04/E04b).

Inference only needs AutoShot's per-frame probabilities, the 48x27 frames and a Linux/Windows build of the unmodified
SBDV2 library (for its feature code). It is NOT used by the application. A frozen model is a joblib dict made by
experiments/e11_freeze_rescue_verifier.py; its SHA-256 belongs in the held-out seal before any held-out inference."""
import numpy as np
from . import legacy, paths, scoring

PFEATS = ["p_at", "p_max_near", "p_run_mean", "p_ctx", "p_contrast", "p_density"]
FLAGS = ["in_as_base", "in_as_low", "in_rescue", "in_omni", "n_sources", "omni_hard", "omni_sudden", "omni_transition", "omni_new", "omni_n_dropped"]


def p_feats(p, a, b):
    n = len(p); a = int(np.clip(a, 0, n - 1)); b = int(np.clip(b, 0, n - 1))
    near = p[max(0, a - 2):min(n, b + 3)]; run = p[a:max(b, a + 1)]
    ctx = np.concatenate([p[max(0, a - 25):max(0, a - 5)], p[min(n, b + 5):min(n, b + 25)]])
    pc = float(ctx.max()) if len(ctx) else 0.0; pm = float(near.max()) if len(near) else 0.0
    dens = float((p[max(0, a - 12):min(n, b + 13)] > 0.10).mean())
    return [float(p[a]), pm, float(run.mean()) if len(run) else 0.0, pc, pm - pc, dens]


def merge(cands):
    """Candidates whose official intervals come within 2 frames of each other are one event; the representative cut is the
    highest-priority member (AutoShot official > OmniShotCut > AutoShot low > rescue)."""
    cands = sorted(cands, key=lambda r: (r["a"], r["b"])); groups = []
    for r in cands:
        if groups and r["a"] - 0.5 <= groups[-1]["hi"] + 2:
            groups[-1]["m"].append(r); groups[-1]["hi"] = max(groups[-1]["hi"], r["b"] + 0.5)
        else:
            groups.append(dict(m=[r], hi=r["b"] + 0.5))
    out = []
    for g in groups:
        rep = min(g["m"], key=lambda r: r["rank"]); kinds = {r["kind"] for r in g["m"]}
        om = [r for r in g["m"] if r["kind"] == "omni"]
        out.append(dict(a=rep["a"], b=rep["b"], in_as_base=int("as_base" in kinds), in_as_low=int("as_low" in kinds),
                        in_rescue=int("rescue" in kinds), in_omni=int(bool(om)), n_sources=len(kinds),
                        omni_hard=max([r.get("lab_hard_cut", 0) for r in om], default=0), omni_sudden=max([r.get("lab_sudden_jump", 0) for r in om], default=0),
                        omni_transition=max([r.get("lab_transition", 0) for r in om], default=0), omni_new=max([r.get("lab_new_start", 0) for r in om], default=0),
                        omni_n_dropped=max([r.get("n_dropped", 0) for r in om], default=0)))
    return out


def candidates_and_features(probs, frames, engine, local_names):
    """Returns (ab (N, 2), X (N, 46), merged candidate dicts) for ONE video."""
    V1, V3, VO, _ = legacy.modules()
    n = len(frames); p = np.zeros(n, np.float32); m = min(n, len(probs)); p[:m] = np.asarray(probs, np.float32)[:m]
    base = set(scoring.bounds_of_scenes(scoring.official_autoshot_scenes(probs)))
    asc = [dict(a=int(r["a"]), b=int(r["b"])) for r in V1.candidates(probs, frames, 0.296, 0.10)]
    asc = [dict(r, kind="as_base" if (r["a"], r["b"]) in base else "as_low", rank=0 if (r["a"], r["b"]) in base else 2) for r in asc]
    sig = V3.frame_signals(frames.astype(np.float32) / 255.0, np.zeros(n, np.float32))
    resc = [dict(a=r["a"], b=r["b"], kind="rescue", rank=3) for r in VO.rescue_candidates(sig, asc, 4.0, 0.05)]
    mc = merge(asc + resc); ab = np.array([(r["a"], r["b"]) for r in mc], int).reshape(-1, 2)
    if not len(ab):
        return ab, np.zeros((0, 30 + len(PFEATS) + len(FLAGS)), np.float32), mc
    ab_, _, Xall, names = engine.features(frames, cuts=[tuple(map(int, x)) for x in ab], lenient=True)
    assert np.array_equal(np.asarray(ab_), ab), "engine changed the candidate list"
    Xc = Xall[:, [names.index(f) for f in local_names]]
    Xp = np.array([p_feats(p, a, b) for a, b in ab], np.float32)
    Xf = np.array([[r[f] for f in FLAGS] for r in mc], np.float32)
    return ab, np.concatenate([Xc, Xp, Xf], 1), mc


def predict_scenes(frozen, probs, frames, engine, local_names):
    ab, X, _ = candidates_and_features(probs, frames, engine, local_names)
    if not len(ab):
        return np.array([[0, len(frames) - 1]])
    keep = frozen["model"].predict_proba(X)[:, 1] >= frozen["tau"]
    return scoring.scenes_from_cuts([tuple(x) for x in ab[keep]], len(frames))
