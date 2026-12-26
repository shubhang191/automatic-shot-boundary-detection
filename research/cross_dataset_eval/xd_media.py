"""Downloads and constant-memory decoding. Frame i is always the i-th decoded frame (no duplication or dropping), at 48x27
with ffmpeg's default (bicubic) scaling, as in the application's decode_rgb and AutoShot's own get_frames."""
import hashlib, os, shutil, subprocess, time
from pathlib import Path
import numpy as np
from urllib.parse import quote
import xd_labels

ZENODO = "https://zenodo.org/records/14865504/files/{}?download=1"          # BBC Planet Earth videos and shot labels, CC BY 4.0
BBC_LABEL_FILES = ("01_From_Pole_to_Pole.txt", "02_Mountains.txt", "03_Ice Worlds.txt", "04_Great Plains.txt", "05_Jungles.txt",
                   "06_Seasonal_Forests.txt", "07_Fresh_Water.txt", "08_Ocean_Deep.txt", "09_Shallow_Seas.txt", "10_Caves.txt", "11_Deserts.txt")
BBC_VIDEO_MD5 = {1: "cb73c6775b702130c2fedd9e631f33b5", 2: "2cd9b97b8e84597f6dd624dce5f220b2", 3: "fe1d7058137b8e278d12dd9626fb2524",
                 4: "65b20eeb99cee8d7ec33ca1c1150a7d8", 5: "55507d9c86865c935ed0fef21445cf4b", 6: "cb5186c2a9f2810ea2a87cb57d30c057",
                 7: "a814828542abdc95c7b218e3a3277646", 8: "75d6ecf1f5d71b8a047e9d7098bbfb71", 9: "93e7220f3da06122787dd58e538f314d",
                 10: "c459ab183bac0fe29cd74104733ff3d5", 11: "52c8358e2f691dfec353c1c014f4ab20"}
# Imagelab Shot Detector package, linked from the official UniMoRe page: the ten RAI videos AND their shot ground truth.
# (The page's "RAI dataset" zip has the same videos but only scene annotations, so it is not used.)
RAI_ZIP_GDRIVE_ID = "1YDQQw7SaszbIaY3cpOKltc0C30XAE2in"
RAI_ZIP_BYTES = 645254074
RAI_ZIP_SHA256 = "864a8e94e1ff648deb1874bbfdea83e82c0199f8eb761d02c82ae77305e77b66"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def download(url, dest, want_md5=None, tries=6):
    """Resumable curl download; a file with a wrong md5 is deleted and reported."""
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True); part = dest.with_name(dest.name + ".part")
    for k in range(tries):
        r = subprocess.run(["curl", "-fL", "--retry", "3", "--connect-timeout", "30", "-sS", "-C", "-", "-o", str(part), url], capture_output=True, text=True)
        if r.returncode == 0:
            break
        if r.returncode == 33 or "416" in r.stderr:     # the server refused to resume: start again
            part.unlink(missing_ok=True)
        time.sleep(min(60, 5 * 2 ** k))
    else:
        raise RuntimeError(f"download failed after {tries} tries: {r.stderr.strip()[-300:]}")
    if want_md5 and md5(part) != want_md5:
        part.unlink(); raise RuntimeError(f"{dest.name}: md5 differs from the published value; the partial file was deleted, run again")
    os.replace(part, dest)
    return dest


def bbc_labels(scratch):
    """Folder with the 11 official shot files, downloaded from the Zenodo record and checked against their published md5."""
    folder = Path(scratch) / "bbc_gt"
    for e, name in enumerate(BBC_LABEL_FILES, 1):
        dest, want = folder / name, xd_labels.BBC_LABEL_MD5[e]
        if not (dest.is_file() and md5(dest) == want):
            download(ZENODO.format(quote(name)), dest, want)
    return folder


def bbc_video(episode, scratch, drive_copy=None):
    """(path, is_temporary). A Drive copy with the published md5 is reused and never deleted."""
    if drive_copy and Path(drive_copy).is_file():
        if md5(drive_copy) == BBC_VIDEO_MD5[episode]:
            return Path(drive_copy), False
        print(f"{drive_copy} does not have the published md5; downloading a fresh copy instead")
    name = f"bbc_{episode:02d}.mp4"; dest = Path(scratch) / name
    if not (dest.is_file() and md5(dest) == BBC_VIDEO_MD5[episode]):
        download(ZENODO.format(name), dest, BBC_VIDEO_MD5[episode])
    return dest, True


def rai_archive(drive_dir, scratch):
    """The official package: a copy in the RAI Drive folder if the user put one there, else a gdown download to scratch."""
    for p in sorted(Path(drive_dir).glob("*.zip")):
        if p.stat().st_size == RAI_ZIP_BYTES and _sha256(p) == RAI_ZIP_SHA256:
            return p
    dest = Path(scratch) / "ShotDetector.zip"
    if not (dest.is_file() and _sha256(dest) == RAI_ZIP_SHA256):
        import gdown
        gdown.download(id=RAI_ZIP_GDRIVE_ID, output=str(dest), quiet=False)
        if not dest.is_file() or _sha256(dest) != RAI_ZIP_SHA256:
            raise RuntimeError(f"RAI download failed or the file changed. Open https://drive.google.com/file/d/{RAI_ZIP_GDRIVE_ID}/view in a "
                               f"browser, download it, put the zip in {drive_dir} and run this cell again.")
    return dest


def _sha256(path):
    import xd_env
    return xd_env.sha256(path)


def extract_rai(path, out):
    """Only video_rai/ is extracted (the package also has compiled Windows binaries, which are ignored). Returns the folder."""
    import zipfile
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for m in z.infolist():
            name = Path(m.filename)
            if name.parent.name == "video_rai" and name.name.endswith(("_gt.txt", ".mp4")):
                with z.open(m) as src, open(out / name.name, "wb") as dst:          # flat copy: archive paths are never used
                    shutil.copyfileobj(src, dst, 1 << 22)
    return out


def _passthrough_flag():
    """ffmpeg 5.1+ has -fps_mode; Colab's 4.4 only has -vsync."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"], capture_output=True, text=True, errors="replace")
    return ["-fps_mode", "passthrough"] if "-fps_mode" in r.stdout else ["-vsync", "passthrough"]


def decode_raw(video, width, height, out):
    """Every decoded frame as raw RGB bytes straight to a file. Returns (frame count, ffmpeg warnings)."""
    out = Path(out); err = out.with_name(out.name + ".err")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-map", "0:v:0", "-an", "-sn", "-dn", *_passthrough_flag(),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-"]
    with open(out, "wb") as f, open(err, "wb") as e:
        rc = subprocess.run(cmd, stdout=f, stderr=e).returncode
    msg = err.read_text(errors="replace")[-600:]; err.unlink(); size = out.stat().st_size; fb = width * height * 3
    if rc or size == 0 or size % fb:
        out.unlink(); raise RuntimeError(f"ffmpeg failed on {Path(video).name} (exit {rc}, {size} bytes): {msg}")
    return size // fb, msg


def open_raw(path, width, height):
    n = Path(path).stat().st_size // (width * height * 3)
    return np.memmap(path, np.uint8, "r", shape=(n, height, width, 3))
