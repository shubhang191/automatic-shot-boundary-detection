"""Label parsers for RAI and BBC Planet Earth, and for TransVLM's independent re-annotation of both.

One convention everywhere after parsing: scenes [[start, end], ...], zero-based frame numbers, inclusive ends; a
transition (a, b) has a = last frame of the outgoing shot and b = first frame of the incoming shot.

BBC (checked against the 11 published files): tab-separated "start end", zero-based, inclusive ends, a gap between two
shots is a gradual transition. Three pairs share one frame (next start == previous end); they are read as hard cuts.
RAI: the official "RAI dataset" zip only holds SCENE annotations (groups of shots, one-based). The shot ground truth is in
the authors' other download, the Imagelab Shot Detector package (video_rai/<archive number>_gt.txt): zero-based, inclusive
ends, gaps for gradual transitions. Its ten videos are byte-identical to 1.mp4 ... 10.mp4 of the dataset zip.
Every dataset must also pass the detector-free alignment gate (``alignment``) before any score is computed.
"""
import hashlib, json, re
from pathlib import Path
import numpy as np
import xd_env  # noqa: F401
from sbdlab import scoring

FPS = 25.0                  # all RAI and BBC videos (TransVLM videos.json)
BBC_NAMES = {1: "01_From_Pole_to_Pole", 2: "02_Mountains", 3: "03_Ice Worlds", 4: "04_Great Plains", 5: "05_Jungles",
             6: "06_Seasonal_Forests", 7: "07_Fresh_Water", 8: "08_Ocean_Deep", 9: "09_Shallow_Seas", 10: "10_Caves", 11: "11_Deserts"}
# md5 of the shot label files published with Zenodo record 14865504
BBC_LABEL_MD5 = {1: "6e99acce5adbbd0ae3573dacfaf5fcda", 2: "d181880f7740bc28f3132accd5bbabdb", 3: "fbf04a3c2718b9868d74161ea7cbdf0d",
                 4: "c209c86c18ce8ee244ede85b93cd8c62", 5: "c4fcf643fcbb02fd9d7f743a8eaa9de7", 6: "b7c00a0c62ad053cda9bce1d2315712e",
                 7: "33b0ff64c13fe21ab85703f3269e1c2c", 8: "30237ead696dc829a1ebbb2cea3b2046", 9: "15ce64f0d8edb7e920dcfbfc56025f7b",
                 10: "11b8bd42b0d245fe3bbf49c81d9a09dd", 11: "a7bd2eeee6b21da7d8e81b455e597f7c"}
# RAI video number (dataset zip, TransVLM) -> archive number (shot detector package), matched by CRC-32 and size of the MP4s
RAI_ARCHIVE_ID = {"1": "23553", "2": "23557", "3": "23558", "4": "21867", "5": "21829",
                  "6": "25008", "7": "25009", "8": "25010", "9": "25011", "10": "25012"}
# Two typing errors in the official files, corrected row by row (written in every result file under labels):
#  video 4: "11800 11314" follows a shot that ends at 11179, so the start is 11180 (digits swapped).
#  video 8: "632 621", "622 682" is one cut at 622 where nothing changes in the picture. The cut is at 662: largest frame
#           difference of the neighbourhood, and also in the authors' own comparison file and in TransVLM's labels.
RAI_CORRECTIONS = {"4": {(11800, 11314): (11180, 11314)}, "8": {(632, 621): (632, 661), (622, 682): (662, 682)}}
RAI_LABEL_SHA256 = {
    "1": "ca37af5543cdb1fd3c6668c75768752918fb12b3180fbedbaf41942b64bed41c",
    "2": "d2859aea1bd2cd0266b803d943e692178e9c9461498faeac44ca3cb4ed3794b3",
    "3": "5beb0123279300293d40cfb7ecd174f97d1f3fb07eeb9485f55fce37d1d0aacd",
    "4": "75db5b130323b6e377e050928ab7d33ef10de67b5dd822ba059d09db4fccd76f",
    "5": "0ef374ab520ad1ee22cb28613cf9f3fb73ff79592b072447e5377ebd399e5e12",
    "6": "dcf69cc9bce3c0f9cec3ba22cc5713117c6863b0eab7d4c9c4d877ad76ea89eb",
    "7": "e4c1b4eac5030efc7f8d987736f6d0f11e2e39e7d3297c05241579a24b937609",
    "8": "8bdd497f3a7123623b09286bd41c40a39f2ef48ef4380797cba95c90b9cdba9b",
    "9": "21add8dcc1337343493725d9303882f7555dc1b6d272af0df1add058fc437eca",
    "10": "b4f9c58f18aa88e3e0e7c86502f25c1f90bce63f742f925067aa1180fb5c6179",
}


class LabelError(ValueError):
    pass


def read_intervals(text):
    """(N, 2) integers from lines of two whole numbers separated by spaces, tabs, commas or semicolons. A header line of
    words is allowed at the top; anything else that is not two integers stops the parser."""
    rows = []
    for k, line in enumerate(text.lstrip("\ufeff").splitlines()):
        t = [x for x in re.split(r"[\s,;]+", line.strip()) if x]
        if not t:
            continue
        if len(t) == 2 and all(re.fullmatch(r"\d+(\.0+)?", x) for x in t):
            rows.append([int(float(x)) for x in t])
        elif not rows and not any(re.search(r"\d", x) for x in t):
            continue
        else:
            raise LabelError(f"line {k + 1}: expected two frame numbers, got {line.strip()[:60]!r}")
    if not rows:
        raise LabelError("no shot intervals found")
    return np.array(rows, np.int64)


def infer_convention(arrays, min_ratio=5.0):
    """Numbering base and end convention of a set of label files written the same way.

    base: the smallest first start over the files must be 0 or 1. end: with inclusive ends a hard cut has
    next_start - end == 1, with exclusive (or shared) ends it has 0; the more frequent value must win clearly."""
    base = min(int(a[0, 0]) for a in arrays)
    if base not in (0, 1):
        raise LabelError(f"cannot infer the numbering base: the smallest first start is {base}")
    gaps = np.concatenate([a[1:, 0] - a[:-1, 1] for a in arrays]) if arrays else np.zeros(0, int)
    n0, n1 = int((gaps == 0).sum()), int((gaps == 1).sum())
    if max(n0, n1) == 0 or max(n0, n1) < min_ratio * max(min(n0, n1), 1):
        raise LabelError(f"cannot infer the end convention: {n0} gaps of 0 and {n1} gaps of 1 frame")
    return dict(base=base, end="exclusive" if n0 > n1 else "inclusive", gaps_0=n0, gaps_1=n1, gaps_larger=int((gaps > 1).sum()))


def to_scenes(arr, base=0, end="inclusive"):
    """Zero-based inclusive scenes, plus the number of shared-frame pairs that were read as hard cuts."""
    if base not in (0, 1) or end not in ("inclusive", "exclusive"):
        raise LabelError("base must be 0 or 1 and end 'inclusive' or 'exclusive'")
    s = np.asarray(arr, np.int64).reshape(-1, 2) - base
    if end == "exclusive":
        s[:, 1] -= 1
    shared = 0
    for i in range(len(s) - 1):
        if s[i + 1, 0] == s[i, 1]:                   # one frame belongs to both shots: the cut is just before it
            s[i, 1] -= 1; shared += 1
    if (s[:, 0] < 0).any() or (s[:, 1] < s[:, 0]).any() or (s[1:, 0] <= s[:-1, 1]).any():
        raise LabelError("intervals are not increasing and disjoint after conversion")
    return s, shared


def kinds(scenes):
    k = scoring.event_kinds(scenes)
    return dict(transitions=len(k), hard=k.count("hard"), gradual=k.count("gradual"))


# ---------------------------------------------------------------- BBC
def load_bbc(folder, check_md5=True):
    """{'bbc_01': scenes, ...} from the 11 official shot files (any file name that starts with the episode number)."""
    folder = Path(folder); out, info = {}, {}
    for e in range(1, 12):
        hits = sorted(p for p in folder.glob("*.txt") if re.match(rf"0?{e}(?!\d)", p.name))
        if len(hits) != 1:
            raise LabelError(f"episode {e}: expected one label file in {folder}, found {[p.name for p in hits]}")
        raw = hits[0].read_bytes(); md5 = hashlib.md5(raw).hexdigest()
        if check_md5 and md5 != BBC_LABEL_MD5[e]:
            raise LabelError(f"{hits[0].name}: md5 {md5} differs from the published file")
        s, shared = to_scenes(read_intervals(raw.decode("utf-8")), 0, "inclusive")
        out[f"bbc_{e:02d}"] = s; info[f"bbc_{e:02d}"] = dict(file=hits[0].name, md5=md5, shared_frame_pairs=shared, **kinds(s))
    return out, info


# ---------------------------------------------------------------- RAI
def load_rai(folder, check_sha=True):
    """{'1': scenes, ...} from the ten official shot files <archive number>_gt.txt in ``folder``. The numbering read from
    the files themselves must agree with the documented one (zero-based, inclusive)."""
    arrs, out, info = {}, {}, {}
    for k, name in RAI_ARCHIVE_ID.items():
        p = Path(folder) / f"{name}_gt.txt"
        if not p.is_file():
            raise LabelError(f"RAI video {k}: {p} is missing")
        raw = p.read_bytes(); h = hashlib.sha256(raw).hexdigest()
        if check_sha and h != RAI_LABEL_SHA256[k]:
            raise LabelError(f"{p.name}: SHA-256 {h} differs from the published file")
        arrs[k] = read_intervals(raw.decode("utf-8")); info[k] = dict(file=p.name, sha256=h)
    conv = infer_convention(list(arrs.values()))
    if (conv["base"], conv["end"]) != (0, "inclusive"):
        raise LabelError(f"the RAI shot files do not look zero-based and inclusive: {conv}")
    for k, a in arrs.items():
        fix = RAI_CORRECTIONS.get(k, {}); a = np.array([fix.get(tuple(map(int, r)), r) for r in a], np.int64)
        # Video 1 has eight "shots" that end one or two frames before they start, between two halves of one long wipe. They
        # hold no frame, so they are removed and the two halves are one gradual transition (as in TransVLM's labels).
        empty = (a[:, 1] < a[:, 0]) & (a[:, 0] - a[:, 1] <= 2)
        out[k], shared = to_scenes(a[~empty], 0, "inclusive")
        info[k].update(shared_frame_pairs=shared, corrected_rows=[[list(x), list(y)] for x, y in fix.items()], empty_shots_removed=int(empty.sum()), **kinds(out[k]))
    return out, dict(convention=conv, videos=info)


# ---------------------------------------------------------------- TransVLM labels
def load_transvlm(dataset, transvlm_root):
    """(raw segments {id: [{'start_time', 'end_time'}, ...]}, videos.json {id: {'num_frames', 'fps', 'duration', ...}})."""
    d = Path(transvlm_root) / "benchmark" / "labels" / dataset
    g = json.loads((d / "ground_truth.json").read_text()); v = json.loads((d / "videos.json").read_text())
    return {k: x["segments"] for k, x in g.items()}, v


def scenes_from_transvlm(segs, n, fps=FPS):
    """TransVLM segments as scenes for the point scorer. Their hard cuts are one frame long, so a segment [s, e] is read
    as a = round(s*fps), b = max(round(e*fps), a+1). (On BBC hard cuts their start equals the official a or a+1 about
    equally often, so single-frame offsets of 1 are label noise; the point scorer's tolerance of 2 frames absorbs them.)
    Returns (scenes, dropped): segments that touch the first or last frame or overlap an earlier one are not transitions
    between two shots and are dropped here. TransVLM's own scorer always receives their raw segments."""
    cuts = []
    for s in segs:
        a = int(round(s["start_time"] * fps)); cuts.append((a, max(int(round(s["end_time"] * fps)), a + 1)))
    # a segment that starts at frame 0 has no outgoing shot
    sc = scoring.scenes_from_cuts([c for c in cuts if c[0] > 0], n)
    return sc, len(cuts) - (len(sc) - 1)


def time_segments(scenes, fps=FPS):
    """Official or predicted transitions in TransVLM's own convention: (a, b) -> [a/fps, b/fps], a hard cut is one frame
    long."""
    return [dict(start_time=a / fps, end_time=b / fps) for a, b in scoring.bounds_of_scenes(scenes)]


# ---------------------------------------------------------------- gates
def alignment(scenes_by_v, diff_by_v, radius=5):
    """Detector-free check that labels and decoded frames line up. For every hard cut (a, b), the offset within +-radius
    of b where the picture changes most; with aligned labels the most frequent offset is 0."""
    off = []
    for v, d in diff_by_v.items():
        for a, b in scoring.bounds_of_scenes(scenes_by_v[v]):
            if b == a + 1 and b - radius >= 1 and b + radius < len(d):
                off.append(int(np.argmax(d[b - radius:b + radius + 1])) - radius)
    h = {k: off.count(k) for k in range(-radius, radius + 1)}
    mode = max(h, key=h.get) if off else None
    share = h[mode] / len(off) if off else 0.0
    return dict(hard_cuts=len(off), histogram=h, modal_offset=mode, modal_share=share, ok=bool(off) and mode == 0 and share >= 0.5)


def agreement(a, b):
    """Point-scorer agreement of two label sets (b scored against a), summed over videos."""
    c = sum(scoring.count(a[v], b[v]) for v in a)
    P, R, F = scoring.prf(c)
    return dict(TP=int(c[0]), FP=int(c[1]), FN=int(c[2]), P=P, R=R, F1=F)
