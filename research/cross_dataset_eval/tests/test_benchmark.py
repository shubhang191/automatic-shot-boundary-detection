"""End to end on ten small synthetic videos (real ffmpeg decoding, real frozen verifiers, stub detector networks)."""
import json, os, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from conftest import needs_engine, synthetic_video
import freeze_x6_postprocessor as FZ
import test_x6
import xd_benchmark as B
import xd_labels as LB
import xd_media as MD
import xd_methods as ME
import xd_metrics as MT
from sbdlab import paths as p1, scoring

pytest.importorskip("transvlm_eval")


class StubOmni:
    size = (48, 27)
    def __init__(self, sc): self.sc = sc
    def predict(self, video):
        rg, intra, prev = [], [], 0
        for s, e in self.sc:
            if s > prev: rg.append([prev, int(s)]); intra.append("Dissolve")
            rg.append([int(s), int(e) + 1]); intra.append("General"); prev = int(e) + 1
        return dict(ranges=rg, intra=intra, inter=["Hard_Cut"] * len(rg))


class StubAutoShot:
    dev = "cpu"
    def __init__(self, p): self.p = p
    def probs(self, frames): return self.p


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rai"); names = list(p1.import_sbdv2()[1].FEATS_LOCAL); T, gt = test_x6.tables(); FZ.freeze(T, sorted(T), gt, names, tmp / "x6")
    tv = tmp / "tv/benchmark/labels/rai"; tv.mkdir(parents=True); V, G, vid = {}, {}, {}
    for i in range(1, 11):
        F, sc, p = synthetic_video(420, seed=i, mean_shot=40); vid[str(i)] = (F, sc, p); (tmp / "mp4").mkdir(exist_ok=True)
        big = F.repeat(4, 1).repeat(4, 2)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "192x108", "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "12", str(tmp / f"mp4/{i}.mp4")], input=big.tobytes(), check=True)
        V[str(i)] = dict(num_frames=420, fps=25.0, duration=16.8); G[str(i)] = dict(duration=16.8, segments=LB.time_segments(sc))
    (tv / "videos.json").write_text(json.dumps(V)); (tv / "ground_truth.json").write_text(json.dumps(G))
    b = B.Benchmark("rai", tmp / "cache", tmp / "tv", scratch=tmp / "scratch", x6_path=tmp / "x6" / FZ.NAME); b.set_labels({k: x[1] for k, x in vid.items()}, {})
    tiny = b.detector("tinycut")
    def det(name): return dict(autoshot=StubAutoShot(vid[det.v][2]), omni=StubOmni(vid[det.v][1]), tinycut=tiny)[name]
    b.detector = det; return b, det, tmp, vid


@needs_engine
def test_full_run_resume_and_exports(bench):
    b, det, tmp, vid = bench; calls = []; P = {}
    for v in b.vids:
        det.v = v; get = lambda: calls.append(v) or (tmp / f"mp4/{v}.mp4", False)
        b.run_base(v, get); P[v] = b.predict(v)
        assert b.run_base(v, get) == [] and len(b.frames(v)) == 420
    assert calls == b.vids                                                       # a finished video is not fetched again
    assert b.check_alignment(P)["ok"]
    for v in b.vids:
        s = P[v]["scenes"]; assert list(s) == [c for c, _, _ in ME.CONFIGS]
        for x in s.values(): assert x[0, 0] >= 0 and x[-1, 1] <= 419 and (x[1:, 0] > x[:-1, 1]).all()
        assert np.array_equal(s["07_omni15_raw"], vid[v][1])
        assert P[v]["b3"]["kept"] - P[v]["b3"]["x6_skipped_overlaps"] == len(s["06_autoshot_b3_x6"]) - 1
    T, notes, files = b.report(P, b.vids, "rai_all10", "RAI")
    o = T["point"].set_index("config").loc["07_omni15_raw"]; assert o.F1 == 1.0 and o.hard_recall == 1.0 and o.gradual_recall == 1.0
    tv = T["transvlm"].set_index("config").loc["07_omni15_raw"]; assert tv.official_ttmean_cl_f1 == tv.transvlm_ttmean_cl_f1 == 1.0 and tv.transvlm_ttmean_mabe_s == 0
    assert T["localisation"].set_index("config").loc["07_omni15_raw"].grad_iou_mean == 1.0
    assert len(T["paired"]) == 10 and T["paired"].smallest_possible_p.eq(2 / 1024).all() and len(T["runtime"]) == 5 + 12
    names = {f.name for f in files}
    for k in ("point", "paired", "localisation", "x6_effect", "transvlm", "runtime"): assert {f"rai_all10_{k}.csv", f"rai_all10_{k}.tex"} <= names
    json.loads((b.root / "results/rai_all10_results.json").read_text()); assert any("b3_details" in n for n in names)
    m = b.cache("1").path("predictions.json").stat().st_mtime_ns; b.predict("1"); assert b.cache("1").path("predictions.json").stat().st_mtime_ns == m


@needs_engine
def test_damaged_cache_is_redone(bench):
    b, det, tmp, _ = bench; v = det.v = "2"; b.run_base(v, lambda: (tmp / "mp4/2.mp4", False)); f = b.cache(v).path("autoshot_probs.npy")
    f.write_bytes(f.read_bytes()[:-8]); assert b.missing(v) == ["autoshot_probs.npy"]
    b.run_base(v, lambda: pytest.fail("the video is not needed")); assert b.missing(v) == []


def test_frame_count_gate(bench):
    b, det, tmp, _ = bench; det.v = "3"; b.tv_videos["3"]["num_frames"] += 1
    try:
        if b.cache("3").meta("frames48.npy"): b.cache("3").path("frames48.npy").unlink()
        with pytest.raises(RuntimeError, match="misaligned"): b.cache_frames("3", tmp / "mp4/3.mp4")
    finally: b.tv_videos["3"]["num_frames"] -= 1


def test_only_public_datasets(): 
    with pytest.raises(ValueError): B.Benchmark("heldout", "/nonexistent", "/nonexistent")


@needs_engine
def test_cli_ram_and_stream(long_video, tmp_path):
    exe = Path(os.environ["SBDV2_LIB"]).with_name("sbdv")
    if not exe.is_file(): pytest.skip("sbdv command line tool not built")
    import shot200_tables as S
    F, sc, _ = long_video; np.save(tmp_path / "f.npy", F); cuts = scoring.bounds_of_scenes(sc); want = S.engine()[0].verify(F, cuts=cuts)["scenes"]
    r = ME.sbdv_cli_check(exe, tmp_path / "f.npy", cuts, want, tmp_path / "w")
    for m in ("ram", "stream"): assert r[m]["exit_code"] == 0 and r[m]["same_shots"], r


def test_exact_sign_flip():
    a = {str(i): np.array([10, 0, 0]) for i in range(3)}; b = {str(i): np.array([5, 0, 5]) for i in range(3)}
    r = MT.exact_sign_flip(a, b); assert r["exact"] and r["p"] == r["p_min"] == 0.25 and MT.exact_sign_flip(a, a)["p"] == 1.0


def test_latex_escapes():
    df = pd.DataFrame([dict(m="A_b & C + D", x=0.5, n=3), dict(m="E", x=np.nan, n=1)]); t = MT.latex(df, [("m", "M", None), ("x", "IoU >= 0.5", ".3f"), ("n", "n", "d")], "c", "l")
    assert r"A\_b \& C $+$ D & 0.500 & 3 \\" in t and "E & -- & 1" in t and r"IoU $\ge$ 0.5" in t


SINTEL = ME.xd_env.REPO / "examples" / "inputs" / "sintel excerpt.mp4"


@needs_engine
@pytest.mark.skipif(not SINTEL.is_file(), reason="example video not present")
def test_real_example_video(bench, tmp_path):
    """The repository's own example clip: real decoding, the real TinyCut network and every frozen verifier. AutoShot and
    OmniShotCut need their checkpoints, so their outputs are stand-ins built from the picture changes."""
    import xd_longvideo as LV
    from sbd_app.video_io import decode_rgb
    b, det, tmp, _ = bench; n, _ = MD.decode_raw(SINTEL, 48, 27, tmp_path / "raw"); F = MD.open_raw(tmp_path / "raw", 48, 27)
    assert n == len(F) and np.array_equal(F, decode_rgb(SINTEL))                        # the application's own decoder
    d = LV.frame_diff(F); p = np.zeros(n, np.float32); p[:-1] = np.clip(d[1:] * 5, 0, 1); det.v = "1"
    raw = scoring.official_autoshot_scenes(p); rg = [[int(a), int(z) + 1] for a, z in raw]; prev = 0; full = []
    for a, z in rg:
        if a > prev: full.append([prev, a, "Dissolve"])
        full.append([a, z, "General"]); prev = z
    if prev < n: full.append([prev, n, "Dissolve"])
    omni = dict(ranges=[x[:2] for x in full], intra=[x[2] for x in full], inter=["Hard_Cut"] * len(full))
    pr, tm, info = b.verifiers().run(F, p, omni, det("tinycut").probs(F))
    assert info["candidates"] > 0 and list(pr) == [c for c, _, _ in ME.CONFIGS] == list(tm)
    for s in pr.values(): assert s[0, 0] >= 0 and s[-1, 1] <= n - 1 and (s[1:, 0] > s[:-1, 1]).all()
