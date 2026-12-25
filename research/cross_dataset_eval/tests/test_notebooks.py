import ast, json, os
from pathlib import Path
import numpy as np
import pytest
import build_notebooks as BN
import xd_colab, xd_env

NBS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))


def code(nb): return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_three_notebooks_match_the_builder():
    assert [p.name for p in NBS] == sorted(BN.NOTEBOOKS)
    for p in NBS: assert p.read_text("utf-8") == BN.render(*BN.NOTEBOOKS[p.name]), "run python build_notebooks.py"


@pytest.mark.parametrize("path", NBS, ids=lambda p: p.name[:2])
def test_json_schema_and_every_cell_compiles(path):
    nb = json.loads(path.read_text("utf-8")); assert nb["nbformat"] == 4 and len(code(nb)) >= 6
    for i, c in enumerate(code(nb)): compile(ast.parse(c), f"{path.name}#{i}", "exec")
    nbformat = pytest.importorskip("nbformat"); nbformat.validate(nbformat.read(path, 4))


@pytest.mark.parametrize("path", NBS, ids=lambda p: p.name[:2])
def test_names_used_by_the_cells_exist(path):
    """Every attribute the cells read from this workspace's modules exists, and every plain name is defined before use."""
    import builtins, importlib
    known = set(dir(builtins)) | {"display"}; mods = {}
    for c in code(json.loads(path.read_text("utf-8"))):
        tree = ast.parse(c)
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    known.add(a.asname or a.name.split(".")[0])
                    if isinstance(n, ast.Import) and (a.name.startswith(("xd_", "x6_", "freeze_x6", "shot200"))): mods[a.asname or a.name] = importlib.import_module(a.name)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store): known.add(n.id)
            elif isinstance(n, (ast.FunctionDef,)): known.add(n.name); known |= {a.arg for a in n.args.args}
            elif isinstance(n, ast.ExceptHandler) and n.name: known.add(n.name)
            elif isinstance(n, ast.Lambda): known |= {a.arg for a in n.args.args}
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load): assert n.id in known, n.id
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in mods: assert hasattr(mods[n.value.id], n.attr), f"{n.value.id}.{n.attr}"
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "B" and "01_" not in path.name:
                import xd_benchmark; assert hasattr(xd_benchmark.Benchmark, n.attr) or n.attr in ("vids", "gates"), n.attr


def test_notebooks_never_name_the_held_out_set_or_write_into_the_repo():
    for p in NBS:
        s = "\n".join(code(json.loads(p.read_text("utf-8")))); assert "sealed" not in s and "heldout" not in s and "git push" not in s and "git commit" not in s


def test_guard_and_pins():
    assert xd_env.check_b3() == xd_env.FROZEN_B3_SHA256
    from sbd_app import config
    assert config.KNOWN_HASHES["autoshot"] == xd_env.AUTOSHOT_CKPT_SHA256 and config.KNOWN_HASHES["omnishotcut_legacy_v15"] == xd_env.OMNI_V15_CKPT_SHA256
    assert config.KNOWN_HASHES["verifier"] == xd_env.GENERIC_SBDM_SHA256
    m = json.loads((xd_env.ROUND1 / "frozen_candidates/MANIFEST.json").read_text())
    assert m["autoshot_hysteresis_decoder"]["lo"] == xd_env.HYST_LO and m["autoshot_hysteresis_decoder"]["hi"] == xd_env.HYST_HI
    assert {k: m["tinycut_decoder_variant"][k] for k in xd_env.TINYCUT_CLOSE3} == xd_env.TINYCUT_CLOSE3 and m["b3_rescue_verifier"]["tau"] == xd_env.B3_TAU


def test_path_report_and_checked_copy(tmp_path, capsys):
    (tmp_path / "a").write_text("x"); xd_colab.show_paths([("a", tmp_path / "a", True), ("b", tmp_path / "b", False)])
    with pytest.raises(FileNotFoundError): xd_colab.show_paths([("b", tmp_path / "b", True)])
    assert xd_colab._first_match(tmp_path, ["no", "a"], xd_env.sha256(tmp_path / "a")).name == "a"
    with pytest.raises(FileNotFoundError, match="Different files"): xd_colab._first_match(tmp_path, ["a"], "0" * 64)


def test_rai_staging_from_the_package(tmp_path, monkeypatch):
    """The whole RAI path with a made-up package: only labels and videos are extracted, and no zip is needed next time."""
    import zipfile
    import xd_benchmark, xd_labels as LB, xd_media as MD
    from conftest import synthetic_video
    d = tmp_path / "tv/benchmark/labels/rai"; d.mkdir(parents=True); drive = tmp_path / "RAI"; drive.mkdir(); V, G, sha = {}, {}, {}
    import hashlib
    with zipfile.ZipFile(drive / "x.zip", "w") as z:
        for k, n in LB.RAI_ARCHIVE_ID.items():
            sc = synthetic_video(400, seed=int(k), mean_shot=20)[1]; V[k] = dict(num_frames=400, duration=16.0); G[k] = dict(segments=LB.time_segments(sc))
            t = "".join(f"{a}\t{b}\n" for a, b in sc); sha[k] = hashlib.sha256(t.encode()).hexdigest()
            z.writestr(f"ShotDetector/video_rai/{n}.mp4", b"x"); z.writestr(f"ShotDetector/video_rai/{n}_gt.txt", t)
        z.writestr("ShotDetector/x64/Release/ilsd.exe", b"MZ"); z.writestr("ShotDetector/video_rai/25008_comparison.txt", "0 1")
    (d / "videos.json").write_text(json.dumps(V)); (d / "ground_truth.json").write_text(json.dumps(G)); monkeypatch.setattr(LB, "RAI_LABEL_SHA256", sha)
    monkeypatch.setattr(MD, "RAI_ZIP_BYTES", (drive / "x.zip").stat().st_size); monkeypatch.setattr(MD, "RAI_ZIP_SHA256", xd_env.sha256(drive / "x.zip"))
    b = xd_benchmark.Benchmark("rai", drive, tmp_path / "tv", scratch=tmp_path / "s"); videos, df = xd_colab.stage_rai(b, drive)
    assert len(videos) == 10 and b.gates["label_agreement_transvlm_vs_official"]["F1"] == 1.0 and df.transitions.min() > 5
    assert sorted(p.suffix for p in (tmp_path / "s/rai/rai_source").iterdir() if p.name != ".complete") == [".mp4"] * 10 + [".txt"] * 10
    (drive / "x.zip").unlink(); monkeypatch.setattr(b, "missing", lambda v: []); assert xd_colab.stage_rai(b, drive)[0] == {}
