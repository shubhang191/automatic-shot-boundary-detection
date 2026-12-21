"""R06: SHA-256 manifest of every input, model, artifact, code file and result of Round 2 (results/MANIFEST.json).

Covers: the SHOT200 input files (round-1 expected hashes, re-verified), the 191 frame caches (one digest over the sorted
per-file hashes), PERSIST weights, TransVLM label files, the locally built SBDV2 library, the frozen round-1 artifacts
(must be unchanged), the PERSIST output manifests written by r01, the cached Round 2 tables, Round 2 code and results.
"""
import hashlib, json, os, platform, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r2lab import common, paths
from sbdlab import data, paths as p1


def digest_of(files):
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode()); h.update(common.sha256(f).encode())
    return h.hexdigest()


def main():
    frozen = common.check_frozen()
    m = dict(note="SHA-256 of every input and artifact used by Round 2; files outside the repository are identified by role, not by path")
    m["shot200_inputs"] = data.verify_inputs()
    frames = sorted((data.root() / "frames").glob("*.npy"))
    m["frame_caches"] = dict(files=len(frames), digest_over_name_and_sha256=digest_of(frames))
    m["persist_v1_2_0_weights"] = {str(p.relative_to(paths.PERSIST_MODEL)): common.sha256(p)
                                   for p in sorted(paths.PERSIST_MODEL.rglob("*")) if p.is_file()}
    m["transvlm_autoshot_test_labels"] = {p.name: common.sha256(p) for p in sorted(paths.TRANSVLM_LABELS.glob("*.json"))}
    lib = Path(os.environ.get("SBDV2_LIB", ""))
    m["sbdv2_library_built_here"] = dict(sha256=common.sha256(lib), note="built on Linux from third_party/sbdv2 in a scratch copy") if lib.is_file() else None
    fz = paths.ROUND1 / "frozen_candidates"
    m["round1_frozen_artifacts_unchanged"] = {p.name: common.sha256(p) for p in sorted(fz.iterdir()) if p.is_file()}
    m["frozen_b3_sha256_checked"] = frozen
    m["shipped_generic_sbdv2_model"] = common.sha256(p1.SHIPPED_GENERIC_MODEL)
    m["persist_outputs"] = {}
    for f in sorted(paths.RESULTS.glob("r01_persist_*.json")):
        r = json.load(open(f))
        m["persist_outputs"][f.stem] = dict(videos=r["videos"], digest_over_name_and_sha256=hashlib.sha256(
            "".join(k + v for k, v in sorted(r["output_sha256"].items())).encode()).hexdigest())
    t = paths.CACHE2 / "r2_tables.joblib"
    m["round2_tables_joblib"] = common.sha256(t) if t.is_file() else None
    m["round2_code"] = {str(p.relative_to(paths.ROUND2)): common.sha256(p) for p in sorted(paths.ROUND2.rglob("*.py"))
                        if "__pycache__" not in p.parts}
    m["round2_results"] = {p.name: common.sha256(p) for p in sorted(paths.RESULTS.glob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    m["software"] = dict(python=platform.python_version())
    for mod in ("numpy", "scipy", "sklearn", "torch", "cv2", "pandas", "joblib", "persist_sbd"):
        try:
            m["software"][mod] = __import__(mod).__version__
        except Exception as e:   # noqa: BLE001
            m["software"][mod] = f"unavailable: {e}"
    try:   # TransVLM's evaluation/ package, pip-installed unchanged from github.com/heygen-com/TransVLM
        from importlib.metadata import version
        m["software"]["transvlm_eval"] = version("transvlm-eval") + " (TransVLM commit 21cf65a, evaluation/)"
    except Exception as e:   # noqa: BLE001
        m["software"]["transvlm_eval"] = f"unavailable: {e}"
    common.write_json("MANIFEST.json", m)
    print(json.dumps({k: (v if not isinstance(v, dict) or len(v) < 8 else f"{len(v)} entries") for k, v in m.items()}, indent=1))


if __name__ == "__main__":
    main()
