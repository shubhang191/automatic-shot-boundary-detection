"""Freeze X6(iii), the learned start/end spans, as a post-processor SEPARATE from the frozen B3 verifier.

Fits the two regressors of r04_segments_intervals.py, X6(iii), on all 191 cached SHOT200 videos: HistGradientBoosting-
Regressor(loss="absolute_error", random_state=0) for ga - a and gb - b on the 59 features, at the event-aware matched
transitions. Writes frozen_x6_span_postprocessor.joblib, x6_training_rows.npz and MANIFEST.json to --out. B3 is only hashed
(before and after).

  SBD_RESEARCH_DATA=... SBDV2_LIB=.../libsbdv.so python freeze_x6_postprocessor.py --out DIR [--tables b_tables.joblib]

The committed frozen_x6/ was made with --tables: the feature values cached by the published r04 run (r2_tables.joblib, "B"),
because recomputing them on another machine can change their last digits and with them the fitted trees. It is written only
if these values reproduce r04's published X6 row exactly. x6_training_rows.npz stays out of git (it is derived SHOT200 data).

Any localisation number of the fitted model on SHOT200 is IN-SAMPLE; the out-of-fold numbers are in r04 and notebook 01.
"""
import argparse, datetime, json, subprocess
from pathlib import Path
import joblib
import numpy as np
import xd_env
import x6_postprocessor as X6

NAME = "frozen_x6_span_postprocessor.joblib"
COMMITTED = xd_env.HERE / "frozen_x6" / NAME      # the file every benchmark uses
ROWS = "x6_training_rows.npz"      # saved because another CPU can change the last digit of a feature, and with it the fit


def freeze(tables, vids, gt, local_names, out, provenance=None):
    """Fit on ``vids`` and write the artifact once. An existing file is never overwritten."""
    import sklearn, numpy
    import shot200_tables as S
    out = Path(out); path = out / NAME
    if path.exists():
        raise FileExistsError(f"{path} exists; a frozen model is never overwritten (choose another folder)")
    b3_before = xd_env.check_b3()
    X, ys, ye = S.x6_training_rows(tables, vids, gt); ms, me = S.fit_x6_rows(X, ys, ye)
    frozen = dict(format=X6.FORMAT, start_model=ms, end_model=me, features=S.feature_names(local_names))
    assert len(frozen["features"]) == X6.N_FEATURES
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / ROWS, X=X, ys=ys, ye=ye); joblib.dump(frozen, path)
    try:
        commit = subprocess.run(["git", "-C", str(xd_env.REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    m = dict(file=NAME, sha256=xd_env.sha256(path), format=X6.FORMAT, created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             recipe="r04 X6(iii): HistGradientBoostingRegressor(loss='absolute_error', random_state=0) for ga-a and gb-b",
             trained_on=f"{len(vids)} SHOT200 videos", matched_transitions=len(X), training_rows_sha256=xd_env.sha256(out / ROWS), features=frozen["features"],
             sklearn=sklearn.__version__, joblib=joblib.__version__, numpy=numpy.__version__, git_commit=commit,
             frozen_b3_sha256_before=b3_before, frozen_b3_sha256_after=xd_env.check_b3(),
             code_sha256={p: xd_env.sha256(xd_env.HERE / p) for p in ("x6_postprocessor.py", "freeze_x6_postprocessor.py", "shot200_tables.py", "xd_longvideo.py")},
             provenance=provenance or {}, status="frozen before any RAI or BBC inference; never refit on them")
    xd_env.write_json(out / "MANIFEST.json", m)
    X6.load(path)                                            # read back through the checked loader
    return m


def refit_matches(out):
    """Refits from the saved training rows (checked against the manifest) and compares the predictions with the frozen file."""
    import shot200_tables as S
    out = Path(out); frozen, m = X6.load(out / NAME)
    if xd_env.sha256(out / ROWS) != m["training_rows_sha256"]:
        raise RuntimeError(f"{ROWS} differs from its manifest")
    z = np.load(out / ROWS); ms, me = S.fit_x6_rows(z["X"], z["ys"], z["ye"])
    return bool(np.array_equal(ms.predict(z["X"]), frozen["start_model"].predict(z["X"])) and
                np.array_equal(me.predict(z["X"]), frozen["end_model"].predict(z["X"])))


def original_tables(path):
    """Tables in this folder's format from the cached r04 inputs {video: n, ab, y_event, X_cpp, X_p, X_flags, X_gr}."""
    return {v: dict(n=t["n"], ab=t["ab"], y=t["y_event"], X59=np.concatenate([t[k] for k in ("X_cpp", "X_p", "X_flags", "X_gr")], 1),
                    X=np.concatenate([t[k] for k in ("X_cpp", "X_p", "X_flags")], 1)) for v, t in joblib.load(path).items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--out", required=True)
    ap.add_argument("--tables", help="cached r04 inputs; without it the features are recomputed from the frame caches")
    a = ap.parse_args()
    xd_env.guard("before freezing"); xd_env.check_pins()
    import shot200_tables as S
    from sbdlab import data
    gt = data.load_gt(); prov = {}
    if a.tables:
        tables = original_tables(a.tables); vids = sorted(tables)
        prov = dict(feature_source="cached inputs of the published r04 run", tables_sha256=xd_env.sha256(a.tables),
                    ground_truth_sha256=xd_env.sha256(data.root() / "drive/gt_scenes_dict_baseline_v2.pickle"))
        assert prov["ground_truth_sha256"] == data.EXPECTED_SHA256["drive/gt_scenes_dict_baseline_v2.pickle"]
    else:
        prov = dict(feature_source="recomputed from the frame caches", shot200_inputs=data.verify_inputs())
        vids = S.videos(); prov["frame_cache_digest"] = S.frame_cache_digest(vids)
        assert prov["frame_cache_digest"] == S.CACHE_DIGEST_191, "the frame caches differ from the published study"
        tables = S.build(vids)
    assert len(vids) == 191 and not set(vids) & set(S.EXCLUDED_9), f"expected the 191 cached videos, found {len(vids)}"
    got, _ = S.b3_x6_r04(tables, vids, gt); want = {k: v for k, v in S.published().items() if k in got}
    bad = [r for r in S.compare(got, want) if not r["ok"]]
    if bad: raise SystemExit(f"these features do not reproduce the published r04 rows, nothing was frozen: {bad}")
    prov.update(r04_x6_row_on_these_features={k: got["B3_X6"][k] for k in want["B3_X6"]}, feature_sha256=S.feature_digests(tables, vids))
    m = freeze(tables, vids, gt, S.engine()[1], a.out, prov)
    assert refit_matches(a.out)
    xd_env.guard("after freezing")
    print(json.dumps({k: m[k] for k in ("file", "sha256", "trained_on", "matched_transitions", "frozen_b3_sha256_after")}, indent=1))


if __name__ == "__main__":
    main()
