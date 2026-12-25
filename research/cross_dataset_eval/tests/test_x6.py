import ast, json
from types import SimpleNamespace
import numpy as np
import pytest
from conftest import synthetic_video  # noqa: F401
import freeze_x6_postprocessor as FZ
import shot200_tables as S
import x6_postprocessor as X6
import xd_env
from sbdlab import paths as p1, scoring


def tables(n_videos=15, seed=0):
    rng = np.random.default_rng(seed); T, gt = {}, {}
    for k in range(n_videos):
        v = f"v{k:02d}"; n = int(rng.integers(600, 1500)); cuts, t = [], 5
        while t < n - 40:
            g = int(rng.integers(0, 12)) if rng.random() < 0.4 else 0; cuts.append((t, t + g + 1)); t += g + int(rng.integers(12, 60))
        gt[v] = scoring.scenes_from_cuts(cuts, n)
        ab = sorted({(max(a + int(rng.integers(-2, 3)), 0), 0) for a, _ in cuts if rng.random() < 0.9} | {(int(x), 0) for x in rng.integers(1, n - 5, 6)})
        ab = np.array([(a, min(a + 1 + int(rng.integers(0, 4)), n - 1)) for a, _ in ab], int)
        X = rng.normal(size=(len(ab), 59)).astype(np.float32); X[rng.random(X.shape) < 0.05] = np.nan
        T[v] = dict(n=n, ab=ab, X=X[:, :46], X59=X, y=S.event_aware(ab, gt[v]))
    T["empty"] = dict(n=50, ab=np.zeros((0, 2), int), X=np.zeros((0, 46), np.float32), X59=np.zeros((0, 59), np.float32), y=np.zeros(0, int))
    gt["empty"] = np.array([[0, 49]])
    return T, gt


class Const:
    def __init__(self, x): self.x = x
    def predict(self, X): return np.full(len(X), float(self.x)) if np.isscalar(self.x) else np.asarray(self.x, float)


def test_parity_with_r04_source():
    """Runs the X6 block of r04_segments_intervals.main itself (cut out of the source, not copied) and compares."""
    T, gt = tables(); vids = sorted(T); rng = np.random.default_rng(1)
    fold = {v: i % 5 for i, v in enumerate(vids)}; kept = {v: rng.random(len(T[v]["ab"])) < 0.7 for v in vids}
    main = next(x for x in ast.parse((xd_env.ROUND2 / "experiments/r04_segments_intervals.py").read_text()).body if isinstance(x, ast.FunctionDef) and x.name == "main")
    src = [ast.unparse(x) for x in main.body]; i = src.index("b3 = runs['R0b']")
    j = next(k for k in range(i, len(src)) if src[k].startswith("for r in range(common.REPS)") and "learned.append" in src[k])
    from r2lab.candidates import event_assignment
    from sklearn.ensemble import HistGradientBoostingRegressor
    TB = {v: dict(t, X_cpp=t["X59"][:, :30], X_p=t["X59"][:, 30:36], X_flags=t["X59"][:, 36:46], X_gr=t["X59"][:, 46:]) for v, t in T.items()}
    ns = dict(runs={"R0b": dict(fold_of=[fold], kept=[kept])}, T={"B": TB}, vids=vids, gt=gt, common=SimpleNamespace(REPS=1), np=np, scoring=scoring,
              event_assignment=event_assignment, HistGradientBoostingRegressor=HistGradientBoostingRegressor)
    exec("\n".join(src[i:j + 1]), ns)
    moved = 0
    for f in range(5):
        ms, me, _ = S.fit_x6(T, [v for v in vids if fold[v] != f], gt)
        for v in (v for v in vids if fold[v] == f):
            t = T[v]; r = X6.apply(dict(start_model=ms, end_model=me), t["ab"], kept[v], t["X59"], t["n"])
            assert np.array_equal(r["scenes"], ns["learned"][0][v]), v
            if f == 4: assert np.array_equal(r["spans"], ns["span_pred"][v])
            moved += int((r["spans"] != t["ab"]).sum())
    assert moved > 50           # the comparison is not trivially about unchanged spans


def test_spans_are_clipped():
    n = 100; ab = np.array([[0, 1], [50, 52], [97, 99], [98, 99]]); X = np.zeros((4, 59))
    for ds, de in ((-500, -500), (500, 500), (500, -500), (-500, 500), (0.4, -0.4), (3, -3)):
        s = X6.predict_spans(Const(ds), Const(de), ab, X, n)
        a2, b2 = s[:, 0], s[:, 1]
        assert (a2 >= 0).all() and (a2 <= n - 2).all() and (b2 >= a2 + 1).all() and (b2 <= n - 1).all()
    assert np.array_equal(X6.predict_spans(Const(0.4), Const(-0.4), ab, X, n), ab)
    assert X6.predict_spans(Const(500), Const(-500), ab, X, n).tolist() == [[98, 99]] * 4


def test_keep_decisions_never_change():
    ab = np.array([[10, 11], [20, 21], [30, 34]]); X = np.zeros((3, 59)); keep = np.array([True, True, False]); before = keep.copy()
    r = X6.apply(dict(start_model=Const([9, -5, 0]), end_model=Const([9, 0, 0])), ab, keep, X, 60)      # the first two spans overlap
    assert np.array_equal(r["keep"], before) and np.array_equal(keep, before)
    assert r["skipped_overlaps"] == 1 and r["native_skipped_overlaps"] == 0
    r = X6.apply(dict(start_model=Const(-1), end_model=Const(2)), ab, keep, X, 60)
    assert scoring.bounds_of_scenes(r["scenes"]) == [(9, 13), (19, 23)]


def test_no_candidates_and_bad_input():
    f = dict(start_model=Const(0), end_model=Const(0))
    assert X6.apply(f, np.zeros((0, 2)), [], np.zeros((0, 59)), 30)["scenes"].tolist() == [[0, 29]]
    with pytest.raises(ValueError): X6.apply(f, [[1, 2]], [True], np.zeros((1, 46)), 30)
    with pytest.raises(ValueError): X6.apply(f, [[1, 2]], [True, False], np.zeros((1, 59)), 30)


def test_scene_builder_equals_the_study_rule():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(5, 80)); a = rng.integers(-1, n, 8); c = [(int(x), int(x + rng.integers(0, 7))) for x in a]
        assert np.array_equal(X6.scenes_from_cuts(c, n)[0], scoring.scenes_from_cuts(c, n))


def test_freeze_round_trip(tmp_path):
    T, gt = tables(); names = list(p1.import_sbdv2()[1].FEATS_LOCAL); b3 = xd_env.sha256(xd_env.FROZEN_B3)
    m = FZ.freeze(T, sorted(T), gt, names, tmp_path / "x6")
    frozen, m2 = X6.load(tmp_path / "x6" / FZ.NAME)
    assert m2["sha256"] == m["sha256"] == xd_env.sha256(tmp_path / "x6" / FZ.NAME) and len(frozen["features"]) == 59
    assert m["frozen_b3_sha256_before"] == m["frozen_b3_sha256_after"] == b3 == xd_env.FROZEN_B3_SHA256
    ms, me, _ = S.fit_x6(T, sorted(T), gt); X = T["v03"]["X59"]
    assert np.array_equal(ms.predict(X), frozen["start_model"].predict(X)) and np.array_equal(me.predict(X), frozen["end_model"].predict(X))
    assert FZ.refit_matches(tmp_path / "x6")
    with pytest.raises(FileExistsError): FZ.freeze(T, sorted(T), gt, names, tmp_path / "x6")
    with open(tmp_path / "x6" / FZ.NAME, "ab") as f: f.write(b"x")
    with pytest.raises(RuntimeError): X6.load(tmp_path / "x6" / FZ.NAME)


def test_changed_training_rows_are_refused(tmp_path):
    T, gt = tables(); FZ.freeze(T, sorted(T), gt, list(p1.import_sbdv2()[1].FEATS_LOCAL), tmp_path)
    with open(tmp_path / FZ.ROWS, "ab") as f: f.write(b"x")
    with pytest.raises(RuntimeError): FZ.refit_matches(tmp_path)


def test_published_numbers_are_readable():
    p = S.published(); assert p["B3_X6"]["TP"] == 18923 and p["B3_native"]["FP"] == 3368 and abs(p["e04b"]["F1_mean"] - 0.849018) < 1e-5
    got = json.loads(json.dumps(p)); assert all(r["ok"] for r in S.compare(got, p)); got["B3_X6"]["TP"] += 1
    assert not all(r["ok"] for r in S.compare(got, p))


def test_reproduction_code_path(tmp_path, monkeypatch):
    """The functions notebook 01 calls, on synthetic tables with one repetition: complete, comparable output."""
    T, gt = tables(); vids = sorted(T); got = dict(e04b=S.b3_e04b(T, vids, gt, reps=1)); r04, run = S.b3_x6_r04(T, vids, gt, reps=1); got.update(r04)
    rows = S.compare(got, S.published()); assert len(rows) == 3 + 8 + 8 and got["B3_native"]["n_gradual"] == got["B3_X6"]["n_gradual"] > 0
    again = S.x6_r04(T, vids, gt, run); assert again == r04["B3_X6"]
    refits = S.x6_refits(T, vids, gt, run, n=3, log=None)
    assert all(r["TP"] + r["FN"] == again["TP"] + again["FN"] for r in refits)


def test_last_digit_noise_can_change_the_fit():
    """Why notebook 01 measures refit noise: with values that differ only in rounding, a last-digit change moves the spans."""
    T, gt = tables(40); vids = sorted(T); rng = np.random.default_rng(0)
    for t in T.values():
        x = np.round(t["X59"], 1); t["X59"] = np.where(rng.random(x.shape) < 0.5, np.nextafter(x, np.float32(np.inf)), x).astype(np.float32)
    X = np.concatenate([T[v]["X59"] for v in vids]); a = S.fit_x6(T, vids, gt)[0].predict(X); N = S.last_digit_noise(T, vids, 0)
    b = S.fit_x6(N, vids, gt)[0].predict(np.concatenate([N[v]["X59"] for v in vids]))
    assert (np.round(a) != np.round(b)).any()


def test_last_digit_noise():
    T, _ = tables(); vids = sorted(T); T["v00"]["X59"][:, 40] = 1; T["v01"]["X59"][:2, 3] = 0.25
    before = {v: t["X59"].copy() for v, t in T.items()}; N = S.last_digit_noise(T, vids, 0)
    for v in vids: assert np.array_equal(T[v]["X59"], before[v], equal_nan=True) and N[v]["ab"] is T[v]["ab"]
    a, b = (np.concatenate([t[v]["X59"] for v in vids]) for t in (T, N)); ok = np.isfinite(a)
    assert np.array_equal(np.isnan(a), np.isnan(b)) and 0.5 < (a != b)[ok].mean() < 0.8
    assert (np.abs(a - b)[ok] <= np.spacing(np.abs(a[ok])) * 1.01).all() and N["v01"]["X59"][0, 3] == N["v01"]["X59"][1, 3]


def test_committed_x6_is_the_published_recipe():
    """The committed file loads, belongs to the unchanged B3 and was fitted on features that reproduce r04 exactly."""
    frozen, m = X6.load(FZ.COMMITTED); want = S.published()["B3_X6"]; p = m["provenance"]
    assert frozen["features"] == m["features"] == S.feature_names(list(p1.import_sbdv2()[1].FEATS_LOCAL))
    assert m["frozen_b3_sha256_before"] == m["frozen_b3_sha256_after"] == xd_env.FROZEN_B3_SHA256 == xd_env.sha256(xd_env.FROZEN_B3)
    assert all(abs(p["r04_x6_row_on_these_features"][k] - want[k]) <= 1e-6 for k in want) and list(p["feature_sha256"]) == m["features"]
    assert m["trained_on"] == "191 SHOT200 videos" and m["sha256"] == xd_env.sha256(FZ.COMMITTED)


def test_feature_digests_find_the_changed_column():
    T, _ = tables(); vids = sorted(T); a = S.feature_digests(T, vids); T["v02"]["X59"][3, 50] = 9; b = S.feature_digests(T, vids)
    assert [k for k in a if a[k] != b[k]] == [list(a)[50]]


@pytest.mark.skipif(not __import__("os").environ.get("SBD_RESEARCH_DATA") or not __import__("os").environ.get("SBDV2_LIB"), reason="needs SHOT200 data and SBDV2_LIB")
def test_tables_on_real_caches(tmp_path, monkeypatch):
    monkeypatch.setenv("SBD_CACHE", str(tmp_path)); from sbdlab import data
    vids = S.videos()[:5]; T = S.build(vids, log=None); gt = data.load_gt(); assert sum(t["y"].sum() for t in T.values()) > 10
    import e04_candidates_features_fusion as E4
    for v in vids: assert T[v]["X59"].shape == (len(T[v]["ab"]), 59) and np.array_equal(T[v]["y"], E4.event_aware(T[v]["ab"], gt[v]))
