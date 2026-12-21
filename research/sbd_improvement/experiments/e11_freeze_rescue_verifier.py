"""E11: Freeze the exploratory "B3" rescue verifier (and the two zero-cost decoder settings) BEFORE any held-out data exists,
so the held-out test can evaluate exactly these, once, with no retuning.

The model is fitted on all 191 SHOT200 videos with frame caches (event-aware labels). Its keep threshold is the one that
maximises out-of-fold micro F1 (duplicate- and source-grouped 5-fold CV over the same videos). Writes
frozen_candidates/b3_rescue_verifier.joblib and frozen_candidates/MANIFEST.json (SHA-256 of the model and of the code).
Any SHOT200 number this script prints for the fitted model is IN-SAMPLE and must not be reported as performance."""
import datetime, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np, joblib
from sklearn.base import clone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbdlab import data, scoring, stats, legacy, paths, cv, rescue_verifier as RV
import e04_candidates_features_fusion as E4

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "frozen_candidates"


def main():
    sbdv, TR = paths.import_sbdv2()
    A = E4.build(); vids = A["vids"]; gt = data.load_gt(); P = data.load_autoshot_probs()
    src_groups = json.load(open(ROOT / "results" / "e07_shared_footage_groups.json"))["candidate_groups"]
    groups = data.video_groups(vids, extra_groups=src_groups)
    tabs = E4.arm(A, "B", ["X_cpp", "X_p", "X_flags"], "y_event")
    # the prototype's own inference path must rebuild exactly the experiment's candidates and features
    eng = sbdv.Model(str(paths.SHIPPED_GENERIC_MODEL), lib=paths.sbdv2_lib())
    for v in vids[::19]:
        ab, X, _ = RV.candidates_and_features(P[v], data.load_frames(v, mmap=False), eng, TR.FEATS_LOCAL)
        assert np.array_equal(ab, tabs[v]["ab"]) and np.allclose(X, tabs[v]["X"], equal_nan=True), v
    proto = clone(legacy.load_bundle("autoshot")["parts"][0]["model"])
    fold_of = stats.group_folds(groups, 5, seed=1000)
    _, _, probs = cv.oof(tabs, vids, gt, proto, fold_of, groups, 7000, fixed_tau=0.5)   # out-of-fold probabilities only
    tau = cv.choose_tau(tabs, vids, gt, probs)
    oof_f1 = scoring.f1(sum(cv.per_video_counts(tabs, vids, gt, probs, tau).values()))
    model = clone(proto).fit(*cv._stack(tabs, vids))
    OUT.mkdir(exist_ok=True)
    frozen = dict(model=model, tau=float(tau), features=list(TR.FEATS_LOCAL) + RV.PFEATS + RV.FLAGS, label_rule="event-aware",
                  candidates="AutoShot runs p>0.10 (base 0.296) + rescue peaks (ratio 4, min 0.05, pad 3, cap 40), merged within 2 frames",
                  trained_on=f"{len(vids)} SHOT200 videos with frame caches", sklearn=__import__("sklearn").__version__)
    mpath = OUT / "b3_rescue_verifier.joblib"
    if mpath.exists(): raise FileExistsError("a frozen model is never overwritten; make a new version instead")
    joblib.dump(frozen, mpath)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    code = {str(p.relative_to(ROOT)): sha(p) for p in [ROOT / "sbdlab" / "rescue_verifier.py", ROOT / "sbdlab" / "legacy.py", ROOT / "sbdlab" / "scoring.py",
                                                         Path(__file__)]}
    try: commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception: commit = None
    manifest = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), git_parent_commit=commit,
                    status="EXPLORATORY candidates frozen for a single held-out test; not used by the application",
                    b3_rescue_verifier=dict(file=mpath.name, sha256=sha(mpath), tau=float(tau), oof_f1_used_to_pick_tau=oof_f1,
                                            sbdv2_feature_source=str(paths.SHIPPED_GENERIC_MODEL.relative_to(paths.REPO)) + " (features only; its trees are not used)",
                                            needs="AutoShot probabilities, 48x27 frames, unmodified SBDV2 library"),
                    autoshot_hysteresis_decoder=dict(lo=0.05, hi=0.30, source="E05: chosen identically in all 50 training folds"),
                    tinycut_decoder_variant=dict(mode="runs", thr=0.9, close=3, max_hard=2, source="E06: chosen in 49 of 50 training folds"),
                    code_sha256=code, frozen_production_assets_untouched=True)
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
