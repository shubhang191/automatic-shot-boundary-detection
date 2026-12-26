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


def write_rai(folder, shift=0):
    """Ten label files shaped like the official ones, with their two typing errors and an empty shot in video 1."""
    for k, n in LB.RAI_ARCHIVE_ID.items():
        rows = [tuple(r) for r in SC + shift]
        if k == "1": rows = [(0, 99), (112, 110), (125, 199), (200, 700)]
        if k == "4": rows = [(0, 11042), (11043, 11179), (11800, 11314), (11315, 11425), (11426, 14759)]
        if k == "8": rows = [(0, 604), (605, 631), (632, 621), (622, 682), (683, 14999)]
        (folder / f"{n}_gt.txt").write_text("".join(f"{a}\t{b}\n" for a, b in rows))


def test_rai_loader(tmp_path):
    write_rai(tmp_path); gt, info = LB.load_rai(tmp_path, check_sha=False); v = info["videos"]
    assert sorted(gt, key=int) == [str(i) for i in range(1, 11)] and np.array_equal(gt["2"], SC)
    assert scoring.bounds_of_scenes(gt["1"]) == [(99, 125), (199, 200)] and v["1"]["empty_shots_removed"] == 1
    assert (11179, 11180) in scoring.bounds_of_scenes(gt["4"]) and v["4"]["corrected_rows"] == [[[11800, 11314], [11180, 11314]]]
    assert scoring.bounds_of_scenes(gt["8"]) == [(604, 605), (631, 632), (661, 662), (682, 683)]
    with pytest.raises(LB.LabelError, match="SHA-256"): LB.load_rai(tmp_path)
    write_rai(tmp_path, shift=1); (tmp_path / "23553_gt.txt").write_text("1 100\n101 701\n")
    for k in ("4", "8"): (tmp_path / f"{LB.RAI_ARCHIVE_ID[k]}_gt.txt").write_text("".join(f"{a} {b}\n" for a, b in SC + 1))
    with pytest.raises(LB.LabelError, match="zero-based"): LB.load_rai(tmp_path, check_sha=False)
    (tmp_path / "25012_gt.txt").unlink()
    with pytest.raises(LB.LabelError, match="missing"): LB.load_rai(tmp_path, check_sha=False)


def test_alignment_gate():
    F, sc, _ = synthetic_video(1500, seed=2); d = {"v": legacy.frame_diff(F)}
    assert LB.alignment({"v": sc}, d)["ok"]
    r = LB.alignment({"v": scoring.scenes_from_cuts([(a + 1, b + 1) for a, b in scoring.bounds_of_scenes(sc)], 1500)}, d); assert not r["ok"] and r["modal_offset"] == -1


def test_official_rai_files_if_present():
    import os
    d = os.environ.get("RAI_GT_DIR")
    if not d: pytest.skip("set RAI_GT_DIR to check the real files")
    gt, info = LB.load_rai(d); v = info["videos"].values()
    assert sum(i["transitions"] for i in v) == 977 and sum(i["hard"] for i in v) == 723 and sum(i["empty_shots_removed"] for i in v) == 8


def test_drive_labels_if_present():
    import os
    d = os.environ.get("BBC_GT_DIR")
    if not d: pytest.skip("set BBC_GT_DIR to check the real files")
    gt, info = LB.load_bbc(d); assert sum(i["transitions"] for i in info.values()) == 4844 and sum(i["shared_frame_pairs"] for i in info.values()) == 3


def test_bbc_labels_come_from_zenodo(tmp_path, monkeypatch):
    import hashlib, xd_media as MD
    urls = []
    def fake(url, dest, want_md5=None):
        urls.append(url); dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(dest.name.encode())
    monkeypatch.setattr(MD, "download", fake)
    monkeypatch.setattr(LB, "BBC_LABEL_MD5", {e: hashlib.md5(n.encode()).hexdigest() for e, n in enumerate(MD.BBC_LABEL_FILES, 1)})
    d = MD.bbc_labels(tmp_path)
    assert len(urls) == 11 and any("03_Ice%20Worlds.txt" in u for u in urls) and sorted(p.name for p in d.iterdir()) == sorted(MD.BBC_LABEL_FILES)
    MD.bbc_labels(tmp_path); assert len(urls) == 11                      # correct files are not downloaded again
