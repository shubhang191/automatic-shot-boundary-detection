import json, shutil, subprocess
import numpy as np
import pandas as pd
import pytest
import se_agree as AG, se_colab as SC, se_data as D, se_media as MD, se_pack, se_pick, se_sheets, se_spans as P
from conftest import fake_dataset

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


def video(path, F):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "48x27", "-r", "25", "-i", "-", "-vf", "scale=192:108:flags=neighbor", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    p.communicate(np.asarray(F).tobytes()); return path


@pytest.fixture(scope="module")
def two():
    return fake_dataset("rai", k=3, n=1500, seed=1), fake_dataset("bbc", k=2, n=1500, seed=20)


@needs_ffmpeg
def test_pictures_have_the_right_frame_numbers(tmp_path, two):
    F = two[0].frames("rai_01"); f = video(tmp_path / "a.mp4", F); ids = list(range(40, 140)) + [700]; p = MD.pick_frames(f, ids); assert sorted(p) == ids
    e = MD.check_numbering(p, F); assert min(e, key=e.get) == 0
    with pytest.raises(RuntimeError, match="line up"): MD.check_numbering({i + 2: b for i, b in p.items()}, F)
    with pytest.raises(RuntimeError, match="ended at frame 1500"): MD.pick_frames(f, [5000])
    MD.save_pics(tmp_path / "x/p.npz", p); assert MD.load_pics(tmp_path / "x/p.npz") == p


def test_pack_is_balanced_blind_and_repeatable(two):
    kw = dict(n_gradual=12, n_false=(2, 2), n_tv=(1, 1), n_hard=(3, 3), n_repeat=5); I = se_pick.pack_items(*two, **kw); assert I == se_pick.pack_items(*two, **kw) and len({i["id"] for i in I}) == len(I)
    k = pd.Series([i["kind"] for i in I if not i["repeat_of"]]).value_counts(); assert k["official_gradual"] == 24 and k["official_hard_cut"] == 6; first = {i["id"]: n for n, i in enumerate(I)}
    r = [i for i in I if i["repeat_of"]]; assert len(r) == 5 and all(first[i["repeat_of"]] < len(I) // 2 <= first[i["id"]] for i in r)
    for i in I:
        assert i["lo"] <= i["a"] < i["b"] <= i["hi"] and i["a"] <= i["first"] <= i["b"]; d = two[0] if i["ds"] == "rai" else two[1]
        assert not [c for c in P.cuts_of(d.gt[i["v"]]) if c != (i["a"], i["b"]) and c[0] >= i["lo"] and c[1] <= i["hi"] and not P.overlaps(c, (i["a"], i["b"]))]


@needs_ffmpeg
def test_sheets_and_pages_from_real_video_files(tmp_path, two):
    DS = {"rai": two[0], "bbc": two[1]}; G = se_pick.error_groups(*two); I = se_pick.pack_items(*two, n_gradual=6, n_false=(1, 1), n_tv=(1, 1), n_hard=(1, 1), n_repeat=2); n = lambda d, v: DS[d].n(v)
    two[1].bench = type("B", (), {"release_local": lambda self, v: None})(); assert G["E_official_and_transvlm_labels_differ_most"]
    pics = SC.collect(DS, SC.wanted_frames(G, I, n), lambda d, v: (video(tmp_path / f"{v}.mp4", DS[d].frames(v)), True), tmp_path / "pics"); assert not list(tmp_path.glob("*.mp4"))
    assert SC.collect(DS, SC.wanted_frames(G, I, n), None, tmp_path / "pics").keys() == pics.keys()              # second run: nothing is decoded again
    f = [x for k, ev in G.items() if ev for x in se_sheets.sheets(k, ev, pics, n, tmp_path / "sheets")]; assert f and all(x.stat().st_size > 5000 for x in f)
    files, z = se_pack.build(I, pics, tmp_path / "pack"); s = files[0].read_text(); assert z.is_file() and "/*DATA*/" not in s and '"items":[' in s
    for word in ("rai", "bbc", "official_", "transvlm", '"kind"', '"repeat_of"', '"lo"'): assert word not in s.split("const DATA=")[1].split("const TYPES")[0].split('"f":')[0].lower() and f'{word}_0' not in s, word


def answers(I, who, rng, noise, folder, per=5):
    """A made-up person whose marks differ from the reference by up to ``noise`` frames."""
    for p in range(0, len(I), per):
        L = []
        for i in I[p:p + per]:
            none = i["kind"] == "false_cut_of_all_detectors"; j = (lambda: 0) if i["b"] == i["a"] + 1 else lambda: int(rng.integers(-noise, noise + 1)); a, b = max(i["a"] + j(), i["lo"]), min(i["b"] + j(), i["hi"])
            L.append(dict(id=i["id"], frames=i["hi"] - i["lo"] + 1, type="none" if none else "cut" if i["b"] == i["a"] + 1 else "dissolve", s=None if none else a - i["lo"], e=None if none else max(b, a + 1) - i["lo"], unsure=False, seconds=20, visits=1))
        (folder / f"answers_{who}_page_{p // per + 1:02d}.json").write_text(json.dumps(dict(format="start-end-answers/1", pack="start-end-v1", page=p // per + 1, annotator=who, saved="2027-01-02T10:00:00Z", items=L)))


def test_agreement_tables(tmp_path, two):
    I = se_pick.pack_items(*two, n_gradual=14, n_false=(2, 2), n_tv=(1, 1), n_hard=(3, 3), n_repeat=6); key = dict(pack="start-end-v1", items=I); rng = np.random.default_rng(0)
    answers(I, "A", rng, 0, tmp_path); answers(I, "B", rng, 3, tmp_path); T, left = AG.read_answers(tmp_path, key); assert left == 0 and len(T) == 2 * len(I)
    y, s = AG.pairs(T); assert y.kappa_yes_no[0] == 1 and .5 < s.mean_IoU[0] < 1 and s.low[0] <= s.mean_IoU[0] <= s.high[0] and s.start_diff_median[0] <= 3 and len(AG.repeats(T)) == 2
    DS = {"rai": two[0], "bbc": two[1]}; C = AG.against(T, {"official": {n: d.gt for n, d in DS.items()}, "AutoShot": {n: {v: d.pred[v][D.AUTOSHOT] for v in d.vids} for n, d in DS.items()}}).set_index(["source", "person"]).mean_IoU
    assert C["official", "A"] == 1 > C["official", "B"] > C["AutoShot", "A"]; V = AG.verdicts(T); assert V.loc[("official_gradual", "A"), "says_transition"] == 1 and V.loc[("official_hard_cut", "B"), "cut"] == 1
    for f in tmp_path.glob("answers_B_*"): f.unlink()
    T, _ = AG.read_answers(tmp_path, key); y, s = AG.pairs(T); assert not len(y) and len(AG.repeats(T)) == 1        # one person alone also works


def test_unfinished_items_are_counted_and_newer_files_win(tmp_path, two):
    I = se_pick.pack_items(*two, n_gradual=3, n_false=(0, 0), n_tv=(0, 0), n_hard=(1, 1), n_repeat=1); answers(I, "A", np.random.default_rng(0), 0, tmp_path, per=50); f = tmp_path / "answers_A_page_01.json"; d = json.loads(f.read_text())
    d["items"][0].update(type=None, s=None, e=None); d["saved"] = "2027-01-03T10:00:00Z"; (tmp_path / "answers_A_page_01 (1).json").write_text(json.dumps(d)); T, left = AG.read_answers(tmp_path, dict(pack="start-end-v1", items=I)); assert left == 1 and len(T) == len(I) - 1
    d["pack"] = "other"; f.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="does not belong"): AG.read_answers(tmp_path, dict(pack="start-end-v1", items=I))


def test_kappa_and_iou():
    assert AG.kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1 and abs(AG.kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9; assert AG.iou((10, 21), (10, 21)) == 1 and AG.iou((10, 11), (10, 11)) == 1 and AG.iou((10, 11), (11, 12)) == 0 and AG.iou((10, 21), (30, 41)) == 0
    assert abs(AG.iou((10, 21), (15, 26)) - 5 / 15) < 1e-9 and AG.iou((10, 21), (12, 33)) == D.SG.interval_iou((10, 21), (12, 33))
