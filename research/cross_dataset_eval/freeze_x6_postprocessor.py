"""Freeze X6(iii), the learned start/end spans, as a post-processor SEPARATE from the frozen B3 verifier.

Fits the two regressors of r04_segments_intervals.py, X6(iii), on all 191 cached SHOT200 videos: HistGradientBoosting-
Regressor(loss="absolute_error", random_state=0) for ga - a and gb - b on the 59 features, at the event-aware matched
transitions. Writes frozen_x6_span_postprocessor.joblib and MANIFEST.json to --out. B3 is only hashed (before and after).

  SBD_RESEARCH_DATA=... SBDV2_LIB=.../libsbdv.so python freeze_x6_postprocessor.py --out DIR

Any localisation number of the fitted model on SHOT200 is IN-SAMPLE; the out-of-fold numbers are in r04 and notebook 01.
"""
import argparse, datetime, json, subprocess
from pathlib import Path
import joblib
import xd_env
import x6_postprocessor as X6

NAME = "frozen_x6_span_postprocessor.joblib"


def freeze(tables, vids, gt, local_names, out, provenance=None):
    """Fit on ``vids`` and write the artifact once. An existing file is never overwritten."""
    import sklearn, numpy
    import shot200_tables as S
    out = Path(out); path = out / NAME
    if path.exists():
        raise FileExistsError(f"{path} exists; a frozen model is never overwritten (choose another folder)")
    b3_before = xd_env.check_b3()
    ms, me, n_fit = S.fit_x6(tables, vids, gt)
    frozen = dict(format=X6.FORMAT, start_model=ms, end_model=me, features=S.feature_names(local_names))
    assert len(frozen["features"]) == X6.N_FEATURES
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(frozen, path)
    try:
        commit = subprocess.run(["git", "-C", str(xd_env.REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    m = dict(file=NAME, sha256=xd_env.sha256(path), format=X6.FORMAT, created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             recipe="r04 X6(iii): HistGradientBoostingRegressor(loss='absolute_error', random_state=0) for ga-a and gb-b",
             trained_on=f"{len(vids)} SHOT200 videos", matched_transitions=n_fit, features=frozen["features"],
             sklearn=sklearn.__version__, joblib=joblib.__version__, numpy=numpy.__version__, git_commit=commit,
             frozen_b3_sha256_before=b3_before, frozen_b3_sha256_after=xd_env.check_b3(),
             code_sha256={p: xd_env.sha256(xd_env.HERE / p) for p in ("x6_postprocessor.py", "freeze_x6_postprocessor.py", "shot200_tables.py", "xd_longvideo.py")},
             provenance=provenance or {}, status="frozen before any RAI or BBC inference; never refit on them")
    xd_env.write_json(out / "MANIFEST.json", m)
    X6.load(path)                                            # read back through the checked loader
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    xd_env.guard("before freezing"); xd_env.check_pins()
    import shot200_tables as S
    from sbdlab import data
    inputs = data.verify_inputs(); vids = S.videos()
    assert len(vids) == 191, f"expected the 191 cached videos, found {len(vids)}"
    digest = S.frame_cache_digest(vids)
    assert digest == S.CACHE_DIGEST_191, "the frame caches differ from the published study"
    m = freeze(S.build(vids), vids, data.load_gt(), S.engine()[1], a.out, dict(shot200_inputs=inputs, frame_cache_digest=digest))
    xd_env.guard("after freezing")
    print(json.dumps({k: m[k] for k in ("file", "sha256", "trained_on", "matched_transitions", "frozen_b3_sha256_after")}, indent=1))


if __name__ == "__main__":
    main()
