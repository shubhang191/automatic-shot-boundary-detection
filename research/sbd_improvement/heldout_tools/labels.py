"""Label files for the held-out set: one JSON file per video and annotator, in the SHOT200 convention.

{
  "schema": "sbd-heldout-labels/1",
  "video_id": "HO001",                      # new IDs, never SHOT-style all-digit IDs
  "canonical_sha256": "<64 hex>",           # the constant-frame-rate file the annotator stepped through (intake report)
  "num_frames": 1234,                       # decoded frame count of that file
  "annotator": "A" | "B" | "ADJ",           # ADJ = adjudicated ground truth
  "guideline_version": "1.0",
  "scenes": [[0, 120], [121, 300], [306, 1233]],   # zero-based, inclusive; a gap of frames = a gradual transition
  "ignore": [[400, 420]]                    # optional ambiguous spans, decided before any inference
}
"""
import json, re
from pathlib import Path
import numpy as np

SCHEMA = "sbd-heldout-labels/1"
ANNOTATORS = {"A", "B", "ADJ"}


def validate(lab):
    """Returns a list of problems (empty = valid)."""
    err = []
    for k in ("schema", "video_id", "canonical_sha256", "num_frames", "annotator", "guideline_version", "scenes"):
        if k not in lab: err.append(f"missing field '{k}'")
    if err: return err
    if lab["schema"] != SCHEMA: err.append(f"schema must be {SCHEMA}")
    vid = str(lab["video_id"])
    if re.fullmatch(r"\d{8,}", vid): err.append("video_id looks like a SHOT-style numeric ID; use the new HO### IDs")
    if not re.fullmatch(r"[0-9a-f]{64}", str(lab["canonical_sha256"])): err.append("canonical_sha256 must be 64 lowercase hex characters")
    if lab["annotator"] not in ANNOTATORS: err.append(f"annotator must be one of {sorted(ANNOTATORS)}")
    n = lab["num_frames"]
    if not isinstance(n, int) or isinstance(n, bool) or n < 1: err.append("num_frames must be a positive integer"); return err
    sc = lab["scenes"]
    if not isinstance(sc, list) or not sc: err.append("scenes must be a non-empty list"); return err
    for i, s in enumerate(sc):
        if not (isinstance(s, list) and len(s) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in s)):
            err.append(f"scene {i} must be [start, end] with integer frames"); return err
        if s[0] > s[1]: err.append(f"scene {i} ends before it starts")
        if i and s[0] <= sc[i - 1][1]: err.append(f"scene {i} overlaps or is not after scene {i - 1}")
    if sc[0][0] != 0: err.append("the first scene must start at frame 0")
    if sc[-1][1] != n - 1: err.append(f"the last scene must end at frame num_frames-1 = {n - 1}")
    ig = lab.get("ignore", [])
    if not isinstance(ig, list): err.append("ignore must be a list"); return err
    for i, s in enumerate(ig):
        if not (isinstance(s, list) and len(s) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in s)) or s[0] > s[1]:
            err.append(f"ignore span {i} must be [start, end] with start <= end"); continue
        if s[0] < 0 or s[1] > n - 1: err.append(f"ignore span {i} is outside the video")
        if i and isinstance(ig[i - 1], list) and len(ig[i - 1]) == 2 and s[0] <= ig[i - 1][1]: err.append(f"ignore span {i} overlaps or is not after span {i - 1}")
    return err


def load(path):
    lab = json.loads(Path(path).read_text(encoding="utf-8"))
    e = validate(lab)
    if e: raise ValueError(f"{path}: " + "; ".join(e))
    return lab


def load_dir(folder, annotator=None):
    """{video_id: label} for every *.json in a folder; refuses duplicates and mixed annotators."""
    out = {}
    for p in sorted(Path(folder).glob("*.json")):
        lab = load(p)
        if annotator and lab["annotator"] != annotator: raise ValueError(f"{p}: annotator {lab['annotator']} != {annotator}")
        if lab["video_id"] in out: raise ValueError(f"{p}: duplicate video_id {lab['video_id']}")
        out[lab["video_id"]] = lab
    return out


def scenes(lab):
    return np.asarray(lab["scenes"], np.int64).reshape(-1, 2)


def boundaries(lab):
    s = scenes(lab)
    return [(int(s[i][1]), int(s[i + 1][0])) for i in range(len(s) - 1)]


def summary(lab):
    b = boundaries(lab); hard = sum(1 for a, c in b if c == a + 1)
    ig = sum(e - s + 1 for s, e in lab.get("ignore", []))
    return dict(video_id=lab["video_id"], annotator=lab["annotator"], frames=lab["num_frames"], boundaries=len(b), hard=hard,
                gradual=len(b) - hard, ignored_frames=ig, ignored_share=ig / lab["num_frames"])


def from_shot_style(video_id, scenes_arr, num_frames, sha, annotator, guideline="1.0", ignore=()):
    """Helper to write a label dict (e.g. from an annotation tool's export)."""
    return dict(schema=SCHEMA, video_id=video_id, canonical_sha256=sha, num_frames=int(num_frames), annotator=annotator,
                guideline_version=guideline, scenes=[[int(a), int(b)] for a, b in np.asarray(scenes_arr).reshape(-1, 2)],
                ignore=[[int(a), int(b)] for a, b in ignore])
