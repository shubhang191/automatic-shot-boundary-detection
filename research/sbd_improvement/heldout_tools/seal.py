"""Seal the adjudicated labels and the frozen systems BEFORE any detector sees the held-out videos, and verify the seal
before scoring. A seal records the SHA-256 of every label file, of the intake report and protocol, and of every frozen
model file, plus the git commit of the code. Scoring refuses to run if any of these has changed.

  python -m heldout_tools.seal create --labels labels/ADJ --intake intake_report.json --protocol protocol.json --out seal.json
  python -m heldout_tools.seal verify --seal seal.json --labels labels/ADJ
"""
import argparse, datetime, hashlib, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heldout_tools import labels as L

REPO = Path(__file__).resolve().parents[3]
FROZEN_FILES = ["models/tinycut/clean_tinycut_s_member.pkl", "models/tinycut/decoder_frozen.json",
                "models/legacy_python/verifier_v15_idea12.joblib", "models/legacy_python/omni_verifier_v15.joblib",
                "third_party/sbdv2/models/generic_local.sbdm"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()


def _git_commit():
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _state(labels_dir, intake=None, protocol=None):
    labs = L.load_dir(labels_dir, "ADJ")                       # validates every file; the ground truth is the adjudicated set
    files = {p.name: sha256(p) for p in sorted(Path(labels_dir).glob("*.json"))}
    combined = hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(files.items())).encode()).hexdigest()
    st = dict(label_files=files, labels_combined_sha256=combined, videos=sorted(labs),
              boundaries=sum(len(L.boundaries(x)) for x in labs.values()),
              frozen_files={f: (sha256(REPO / f) if (REPO / f).is_file() else None) for f in FROZEN_FILES})
    if intake: st["intake_report_sha256"] = sha256(intake)
    if protocol: st["protocol_sha256"] = sha256(protocol)
    return st


def create(labels_dir, out, intake=None, protocol=None):
    if Path(out).exists(): raise FileExistsError(f"{out} exists; a seal is never overwritten")
    st = _state(labels_dir, intake, protocol)
    st.update(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), git_commit=_git_commit(),
              intake_report=str(intake) if intake else None, protocol=str(protocol) if protocol else None)
    Path(out).write_text(json.dumps(st, indent=1), encoding="utf-8")
    return st


def verify(seal_path, labels_dir):
    """Raises RuntimeError listing every difference; returns the seal when everything matches."""
    seal = json.loads(Path(seal_path).read_text(encoding="utf-8"))
    st = _state(labels_dir, seal.get("intake_report"), seal.get("protocol"))
    diff = [k for k in ("label_files", "labels_combined_sha256", "videos", "boundaries", "frozen_files", "intake_report_sha256", "protocol_sha256")
            if k in seal and seal[k] != st.get(k)]
    if diff: raise RuntimeError("seal mismatch in: " + ", ".join(diff))
    return seal


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create"); c.add_argument("--labels", required=True); c.add_argument("--out", required=True)
    c.add_argument("--intake"); c.add_argument("--protocol")
    v = sub.add_parser("verify"); v.add_argument("--seal", required=True); v.add_argument("--labels", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "create":
        st = create(a.labels, a.out, a.intake, a.protocol); print(f"sealed {len(st['videos'])} videos, {st['boundaries']} boundaries: {st['labels_combined_sha256']}")
    else:
        verify(a.seal, a.labels); print("seal verified")


if __name__ == "__main__":
    main()
