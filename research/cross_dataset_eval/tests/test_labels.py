import numpy as np
import pytest
from conftest import synthetic_video
import xd_env
import xd_labels as LB
from sbdlab import legacy, scoring

SC = np.array([[0, 99], [100, 199], [206, 300], [301, 420], [421, 500], [501, 640], [641, 700]])


@pytest.mark.parametrize("base", [0, 1])
@pytest.mark.parametrize("end", ["inclusive", "exclusive"])
def test_every_convention_gives_the_same_scenes(base, end):
    raw = SC + base + np.array([0, end == "exclusive"]); text = "".join(f"{a}\t{b}\r\n" for a, b in raw)
    a = LB.read_intervals(text); c = LB.infer_convention([a]); assert (c["base"], c["end"]) == (base, end)
    s, shared = LB.to_scenes(a, base, end); assert np.array_equal(s, SC) and shared == 0
    assert LB.kinds(s) == dict(transitions=6, hard=5, gradual=1)


def test_reader_formats_and_errors():
    for t in ("0 9\n10 19\n", "0,9\n10,19", "\ufeffstart end\n0;9\n\n10;19\n", "0.0 9.0\n10.000 19.0"):
        assert LB.read_intervals(t).tolist() == [[0, 9], [10, 19]]
    for t in ("", "0 9\n10\n", "0 9 3\n", "0 9\nfoo bar\n", "0.5 9\n", "-1 9\n"):
        with pytest.raises(LB.LabelError): LB.read_intervals(t)


def test_shared_frame_becomes_a_hard_cut():
    s, k = LB.to_scenes([[0, 50], [50, 90], [91, 99]]); assert k == 1 and s.tolist() == [[0, 49], [50, 90], [91, 99]]


def test_ambiguous_files_stop():
    with pytest.raises(LB.LabelError): LB.infer_convention([np.array([[7, 9], [10, 20], [21, 30]])])
    with pytest.raises(LB.LabelError): LB.infer_convention([np.array([[0, 9], [9, 20], [21, 30]])])
    with pytest.raises(LB.LabelError): LB.to_scenes([[0, 50], [40, 90]])


def test_transvlm_round_trip():
    seg = LB.time_segments(SC); assert seg[0] == dict(start_time=99 / 25, end_time=100 / 25)          # a hard cut is one frame long
    s, dropped = LB.scenes_from_transvlm(seg, 701); assert dropped == 0 and np.array_equal(s, SC)
    s, dropped = LB.scenes_from_transvlm([dict(start_time=0.0, end_time=0.04)] + seg, 701); assert dropped == 1 and np.array_equal(s, SC)


def test_bbc_loader(tmp_path):
    for e, n in LB.BBC_NAMES.items(): (tmp_path / f"{n}.txt").write_text("".join(f"{a}\t{b}\n" for a, b in SC + e * np.array([0, 0])))
    gt, info = LB.load_bbc(tmp_path, check_md5=False); assert sorted(gt) == [f"bbc_{e:02d}" for e in range(1, 12)] and info["bbc_10"]["file"] == "10_Caves.txt"
    with pytest.raises(LB.LabelError, match="md5"): LB.load_bbc(tmp_path)
    (tmp_path / "01_From_Pole_to_Pole.txt").unlink()
    with pytest.raises(LB.LabelError, match="episode 1"): LB.load_bbc(tmp_path, check_md5=False)


@pytest.mark.parametrize("layout", ["flat", "folders"])
def test_rai_discovery(tmp_path, layout):
    for i in range(1, 11):
        d = tmp_path / "RAI" / (str(i) if layout == "folders" else ""); d.mkdir(parents=True, exist_ok=True)
        shots, scenes, video = ("shots.txt", "scenes.txt", "video.mp4") if layout == "folders" else (f"{i}_shots.txt", f"{i}_scenes.txt", f"{i}.mp4")
        (d / video).write_bytes(b"x"); (d / shots).write_text("".join(f"{a} {b}\n" for a, b in SC + 1)); (d / scenes).write_text("1 301\n302 701\n")
    (tmp_path / "RAI" / "readme.txt").write_text("hello")
    vids, labels, _ = LB.find_rai_files(tmp_path, {str(i): 701 for i in range(1, 11)})
    assert len(vids) == len(labels) == 10 and all("shots" in p.name for p in labels.values())
    gt, info = LB.load_rai(labels); assert info["convention"]["base"] == 1 and all(np.array_equal(s, SC) for s in gt.values())
    next(tmp_path.rglob("*shots.txt")).unlink()
    with pytest.raises(LB.LabelError): LB.find_rai_files(tmp_path, {str(i): 900 for i in range(1, 11)})


def test_alignment_gate():
    F, sc, _ = synthetic_video(1500, seed=2); d = {"v": legacy.frame_diff(F)}
    assert LB.alignment({"v": sc}, d)["ok"]
    r = LB.alignment({"v": scoring.scenes_from_cuts([(a + 1, b + 1) for a, b in scoring.bounds_of_scenes(sc)], 1500)}, d); assert not r["ok"] and r["modal_offset"] == -1


def test_drive_labels_if_present():
    import os
    d = os.environ.get("BBC_GT_DIR")
    if not d: pytest.skip("set BBC_GT_DIR to check the real files")
    gt, info = LB.load_bbc(d); assert sum(i["transitions"] for i in info.values()) == 4844 and sum(i["shared_frame_pairs"] for i in info.values()) == 3
