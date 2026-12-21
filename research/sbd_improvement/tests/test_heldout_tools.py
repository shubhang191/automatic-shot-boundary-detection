"""Held-out annotation tools: validation, agreement, sealing and sealed scoring (synthetic data only)."""
import json
import numpy as np
import pytest
from heldout_tools import labels as L, agreement, seal, evaluate_sealed

SHA = "a" * 64


def lab(vid, scenes, annot="A", n=100, ignore=()):
    return L.from_shot_style(vid, scenes, n, SHA, annot, ignore=ignore)


def write(folder, labs):
    folder.mkdir(parents=True, exist_ok=True)
    for x in labs: (folder / f"{x['video_id']}_{x['annotator']}.json").write_text(json.dumps(x))


def test_validator_accepts_good_and_rejects_bad_labels():
    good = lab("HO001", [[0, 49], [50, 59], [63, 99]])
    assert L.validate(good) == []
    bad = dict(good, scenes=[[0, 49], [49, 99]]); assert any("overlaps" in e for e in L.validate(bad))
    bad = dict(good, scenes=[[1, 99]]); assert any("frame 0" in e for e in L.validate(bad))
    bad = dict(good, scenes=[[0, 98]]); assert any("num_frames-1" in e for e in L.validate(bad))
    bad = dict(good, video_id="52211794196"); assert any("SHOT-style" in e for e in L.validate(bad))
    bad = dict(good, ignore=[[90, 120]]); assert any("outside" in e for e in L.validate(bad))
    bad = dict(good, annotator="C"); assert L.validate(bad)
    assert L.summary(good)["hard"] == 1 and L.summary(good)["gradual"] == 1


def test_agreement_and_worksheet(tmp_path):
    a = [lab("HO001", [[0, 49], [50, 99]]), lab("HO002", [[0, 29], [30, 59], [60, 99]])]
    b = [lab("HO001", [[0, 49], [50, 99]], "B"), lab("HO002", [[0, 30], [31, 99]], "B")]   # HO002: shifted by 1, one cut missing
    write(tmp_path / "A", a); write(tmp_path / "B", b)
    rep, rows = agreement.run(tmp_path / "A", tmp_path / "B")
    assert rep["counts_B_vs_A"] == [2, 0, 1]
    issues = sorted(r["issue"] for r in rows); assert issues == ["only A", "position differs"]
    write(tmp_path / "A2", a); write(tmp_path / "B2", [dict(x, annotator="B") for x in a])
    rep, rows = agreement.run(tmp_path / "A2", tmp_path / "B2"); assert rep["agreement_f1"] == 1.0 and rows == []


def test_seal_detects_any_change_and_never_overwrites(tmp_path):
    d = tmp_path / "ADJ"; write(d, [lab("HO001", [[0, 49], [50, 99]], "ADJ"), lab("HO002", [[0, 99]], "ADJ")])
    proto = tmp_path / "protocol.json"; proto.write_text(json.dumps(dict(modes=["M"])))
    s = tmp_path / "seal.json"; seal.create(d, s, protocol=proto)
    assert seal.verify(s, d)["videos"] == ["HO001", "HO002"]
    with pytest.raises(FileExistsError): seal.create(d, s)
    f = d / "HO002_ADJ.json"; x = json.loads(f.read_text()); x["scenes"] = [[0, 9], [10, 99]]; f.write_text(json.dumps(x))
    with pytest.raises(RuntimeError): seal.verify(s, d)


def test_sealed_scoring_counts_and_refuses_missing_predictions(tmp_path):
    d = tmp_path / "ADJ"; write(d, [lab("HO001", [[0, 49], [50, 99]], "ADJ"), lab("HO002", [[0, 29], [30, 99]], "ADJ", ignore=[[25, 35]])])
    proto = tmp_path / "protocol.json"
    proto.write_text(json.dumps(dict(modes=["Good", "Bad"], comparisons=[dict(a="Good", b="Bad", role="primary")], bootstrap=dict(resamples=200, seed=1))))
    s = tmp_path / "seal.json"; seal.create(d, s, protocol=proto)
    pr = tmp_path / "pred"; pr.mkdir()
    for vid, good, bad in (("HO001", [[0, 49], [50, 99]], [[0, 99]]), ("HO002", [[0, 99]], [[0, 69], [70, 99]])):
        (pr / f"{vid}_Good.json").write_text(json.dumps(dict(video_id=vid, mode="Good", scenes=good)))
        (pr / f"{vid}_Bad.json").write_text(json.dumps(dict(video_id=vid, mode="Bad", scenes=bad)))
    rep, per = evaluate_sealed.evaluate(s, d, pr, proto)
    m = {r["mode"]: r for r in rep["modes"]}
    assert (m["Good"]["TP"], m["Good"]["FP"], m["Good"]["FN"]) == (1, 0, 0)     # HO002's only cut is inside the ignore span
    assert (m["Bad"]["TP"], m["Bad"]["FP"], m["Bad"]["FN"]) == (0, 1, 1)
    (pr / "HO002_Bad.json").unlink()
    with pytest.raises(ValueError): evaluate_sealed.evaluate(s, d, pr, proto)
