"""Read-only replay of the deployed Clean TinyCut S (checkpoint, decoder and feature code exactly as the app loads them).
The checkpoint and decoder file are hash-checked against src/sbd_app/config.py before the pickle is opened."""
import importlib.util, json, pickle, sys
import numpy as np
from . import paths
from .data import sha256

CKPT = paths.REPO / "models" / "tinycut" / "clean_tinycut_s_member.pkl"
DECODER = paths.REPO / "models" / "tinycut" / "decoder_frozen.json"
# Copied from src/sbd_app/config.py KNOWN_HASHES; tests/test_legacy_bridge.py checks they still agree.
DIGESTS = {"tinycut": "b3f52ff114a832094bd20005b408c60f4dc3ea2b1c1a7a129f390e6ade3fcdd0",
           "decoder": "1151c8bdcf0e5eef3b64c4d3ff90b601cda35117787d89d05fde7e711bac919e"}


def lib():
    spec = importlib.util.spec_from_file_location("research_tinycut_lib", paths.REPO / "third_party" / "tinycut" / "tricut2_lib.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def load():
    if sha256(CKPT) != DIGESTS["tinycut"] or sha256(DECODER) != DIGESTS["decoder"]:
        raise RuntimeError("TinyCut checkpoint/decoder differ from the digests the application enforces")
    L = lib()
    with CKPT.open("rb") as f:
        member = pickle.load(f)
    decoder = json.loads(DECODER.read_text())["decoder"]
    assert member["cols"] == list(range(31)) and not member["causal"] and L.n_weights(member) == 18433
    assert decoder == dict(mode="runs", thr=.9, close=2, max_hard=2)
    return L, member, decoder


def features(L, frames):
    return np.concatenate([L.base_numbers(frames), L.struct_features(L.grey(frames).astype(np.float32) / 255), L.consensus(frames)], 1)


def probs(L, member, frames):
    return L.member_probs(member, features(L, frames), dev="cpu")
