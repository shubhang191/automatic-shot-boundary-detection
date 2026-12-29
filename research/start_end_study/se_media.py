"""Original-resolution frames for people to look at. Frame i is the i-th decoded frame, as everywhere in the project; the
pictures are compared with the cached 48x27 frames, so a shifted numbering cannot go unnoticed."""
import io, json, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image
import se_data  # noqa: F401
import xd_media as MD

WIDTH = 320


def size_of(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(video)], capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]; return int(s["width"]), int(s["height"])


def pick_frames(video, wanted, width=WIDTH, quality=62):
    """{frame number: WebP bytes}, decoded in one pass that stops after the last wanted frame."""
    w0, h0 = size_of(video); h = max(2, int(round(width * h0 / w0 / 2)) * 2); wanted = set(int(i) for i in wanted); last, fb, out = max(wanted), width * h * 3, {}
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-map", "0:v:0", "-an", "-sn", "-dn", *MD._passthrough_flag(), "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{h}", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=fb)
    try:
        for i in range(last + 1):
            b = p.stdout.read(fb)
            if len(b) != fb: raise RuntimeError(f"{Path(video).name} ended at frame {i}, but frame {last} is needed")
            if i in wanted:
                f = io.BytesIO(); Image.fromarray(np.frombuffer(b, np.uint8).reshape(h, width, 3)).save(f, "WEBP", quality=quality, method=3); out[i] = f.getvalue()
    finally:
        p.kill(); p.stdout.close(); p.wait()
    return out


def small(jpg): return np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB").resize((48, 27), Image.BICUBIC), np.float32)


def check_numbering(pics, frames48, k=60, shifts=(-2, -1, 0, 1, 2)):
    """Mean difference between the pictures and the cached frames for a few shifts; the smallest must be at shift 0."""
    n = len(frames48); ids = sorted(i for i in pics if 2 <= i < n - 2); ids = [ids[j] for j in np.unique(np.linspace(0, len(ids) - 1, min(k, len(ids))).astype(int))]
    S0 = {i: small(pics[i]) for i in ids}; e = {s: float(np.mean([np.abs(S0[i] - np.asarray(frames48[i + s], np.float32)).mean() for i in ids])) for s in shifts}
    if e[0] > min(e.values()) + .02 or e[0] > 12: raise RuntimeError(f"the pictures do not line up with the cached frames: {e}")
    return {s: round(x, 2) for s, x in e.items()}


def save_pics(path, pics):
    k = sorted(pics); b = b"".join(pics[i] for i in k); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".part.npz")
    np.savez(tmp, ids=np.array(k), size=np.array([len(pics[i]) for i in k]), data=np.frombuffer(b, np.uint8)); os.replace(tmp, path)


def load_pics(path):
    d = np.load(path); e = np.cumsum(d["size"]); b = d["data"].tobytes(); return {int(i): b[x - s:x] for i, s, x in zip(d["ids"], d["size"], e)}
