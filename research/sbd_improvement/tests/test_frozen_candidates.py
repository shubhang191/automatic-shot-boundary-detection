"""The frozen research candidates must stay exactly as frozen (their hashes go into the held-out seal)."""
import hashlib, json
from conftest import RESEARCH


def test_frozen_files_match_their_manifest():
    root = RESEARCH / "frozen_candidates"; m = json.loads((root / "MANIFEST.json").read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(root / m["b3_rescue_verifier"]["file"]) == m["b3_rescue_verifier"]["sha256"]
    for rel, digest in m["code_sha256"].items():
        assert sha(RESEARCH / rel) == digest, f"{rel} changed after the candidates were frozen"
