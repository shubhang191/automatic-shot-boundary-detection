"""Label parsers for RAI and BBC Planet Earth, and for TransVLM's independent re-annotation of both.

One convention everywhere after parsing: scenes [[start, end], ...], zero-based frame numbers, inclusive ends; a
transition (a, b) has a = last frame of the outgoing shot and b = first frame of the incoming shot.

BBC (checked against the 11 published files): tab-separated "start end", zero-based, inclusive ends, a gap between two
shots is a gradual transition. Three pairs share one frame (next start == previous end); they are read as hard cuts.
RAI: the official zip was not available when this was written, so the numbering base (0 or 1) and the end convention
(inclusive or exclusive) are inferred from all ten files together and the parser stops when they are not clear-cut.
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
def _video_number(path, root):
    """Video number 1..10 from the file name, else from the closest folder name."""
    for part in [path.stem] + [p for p in reversed(path.relative_to(root).parts[:-1])]:
        nums = {int(x) for x in re.findall(r"\d+", part)} & set(range(1, 11))
        if len(nums) == 1:
            return nums.pop()
    return None


def find_rai_files(root, num_frames):
    """({id: mp4 path}, {id: shot label path}, report). num_frames: {id: frames}, used to tell shot files from others.

    A shot file has two integer columns and ends near the last frame. If several files of one video qualify, a name
    containing 'shot' (and not 'scene') wins, else the file with the most intervals (scenes group several shots)."""
    root = Path(root); vids, cands, skipped = {}, {}, []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or "__MACOSX" in p.parts:
            continue
        k = _video_number(p, root)
        if p.suffix.lower() in (".mp4", ".avi", ".mov") and k:
            if str(k) in vids:
                raise LabelError(f"two videos for number {k}: {vids[str(k)].name}, {p.name}")
            vids[str(k)] = p
        elif p.suffix.lower() in (".txt", ".csv", ".tsv", "") and k:
            try:
                a = read_intervals(p.read_text("utf-8", errors="strict"))
            except (LabelError, UnicodeDecodeError) as e:
                skipped.append(f"{p.relative_to(root)}: {e}"); continue
            n = num_frames[str(k)]
            if 0.95 * n <= a[-1, 1] <= n + 1:
                cands.setdefault(str(k), []).append((p, len(a)))
            else:
                skipped.append(f"{p.relative_to(root)}: last frame {a[-1, 1]} does not fit a video of {n} frames")
    labels = {}
    for k, c in cands.items():
        named = [x for x in c if re.search("shot", x[0].name + x[0].parent.name, re.I) and not re.search("scene", x[0].name, re.I)]
        pool = sorted(named or c, key=lambda x: -x[1])
        if len(pool) > 1 and pool[0][1] == pool[1][1] and pool[0][0].read_bytes() != pool[1][0].read_bytes():
            raise LabelError(f"video {k}: cannot tell which file holds the shots: {[x[0].name for x in pool]}")
        labels[k] = pool[0][0]
    want = {str(i) for i in range(1, 11)}
    if set(vids) != want or set(labels) != want:
        listing = [str(p.relative_to(root)) for p in sorted(root.rglob("*")) if p.is_file()][:60]
        raise LabelError(f"missing videos {sorted(want - set(vids))}, missing shot labels {sorted(want - set(labels))}; "
                         f"skipped {skipped[:12]}; files {listing}")
    return vids, labels, dict(skipped=skipped, candidates={k: [(str(p.relative_to(root)), n) for p, n in c] for k, c in cands.items()})


def load_rai(label_files, base=None, end=None):
    """{'1': scenes, ...}. The convention is inferred over all files together unless both values are given."""
    arrs = {k: read_intervals(Path(p).read_text("utf-8")) for k, p in label_files.items()}
    conv = infer_convention(list(arrs.values())) if base is None or end is None else dict(base=base, end=end)
    out, info = {}, {}
    for k, a in arrs.items():
        s, shared = to_scenes(a, conv["base"], conv["end"])
        out[k] = s; info[k] = dict(file=Path(label_files[k]).name, first_start=int(s[0, 0]), shared_frame_pairs=shared, **kinds(s))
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
