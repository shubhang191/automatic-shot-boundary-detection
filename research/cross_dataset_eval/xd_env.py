"""Paths, pinned hashes and integrity guards shared by the cross-dataset scripts and notebooks.

Everything outside research/cross_dataset_eval/ is imported READ-ONLY. ``guard()`` is called before and after every
script and notebook stage: it stops if the frozen B3 verifier or any other tracked file of the repository changed.
"""
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROUND1 = REPO / "research" / "sbd_improvement"
ROUND2 = REPO / "research" / "sbd_round2"
for p in (REPO / "src", ROUND1 / "experiments", ROUND1, ROUND2, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

FROZEN_B3 = ROUND1 / "frozen_candidates" / "b3_rescue_verifier.joblib"
FROZEN_B3_SHA256 = "d347333f1bbc24deee62910ae0430c440951ca63ee114c2ee475e373a9daa9a3"
AUTOSHOT_CKPT_SHA256 = "3e85290546ce6d32f4a3581ec2cae87aedd2402246a0d46b4d361a330b4b1fa6"     # src/sbd_app/config.py
OMNI_V15_CKPT_SHA256 = "5bafe33d8d0dde16c6e24fc63dfc580da9d5731804d6e51e1fc8de21d4600999"     # src/sbd_app/config.py
GENERIC_SBDM_SHA256 = "2d939badcbd1f8b1d85659b4187a746ce73211a4018b8721ee28689b7f2ce89d"      # src/sbd_app/config.py
OMNI_HF = dict(repo_id="uva-cv-lab/OmniShotCut_v1.5", filename="OmniShotCut_ckpt.pth",
               revision="1bc678977ad48c65d57d600296d95f97c1be293f")
TRANSVLM_COMMIT = "21cf65a"
PINS = {"scikit-learn": "1.6.1", "joblib": "1.4.2"}       # the versions every frozen joblib file was made with

# Frozen operating points (all fitted or chosen on SHOT200; never changed on RAI or BBC).
AUTOSHOT_THR = 0.296
HYST_LO, HYST_HI = 0.05, 0.30          # E05, frozen_candidates/MANIFEST.json
CPP_TAU = 0.40                         # stored inside generic_local.sbdm
B3_TAU = 0.40                          # stored inside b3_rescue_verifier.joblib
TINYCUT_CLOSE3 = dict(mode="runs", thr=0.9, close=3, max_hard=2)       # E06, frozen_candidates/MANIFEST.json


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def check_sha(path, want, what):
    got = sha256(path)
    if got != want:
        raise RuntimeError(f"{what}: SHA-256 {got} differs from the pinned {want} ({path})")
    return got


def check_b3():
    return check_sha(FROZEN_B3, FROZEN_B3_SHA256, "frozen B3 verifier")


def changed_tracked_files():
    """Tracked files outside research/cross_dataset_eval/ that differ from HEAD (None when git is not available)."""
    try:
        out = subprocess.run(["git", "-C", str(REPO), "-c", "core.autocrlf=false", "diff", "--name-only", "HEAD", "--", ".",
                              ":(exclude)research/cross_dataset_eval"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [x for x in out.splitlines() if x]


def guard(where=""):
    """Frozen B3 unchanged, shipped C++ verifier unchanged, no tracked file outside this folder modified."""
    b3 = check_b3()
    check_sha(REPO / "third_party/sbdv2/models/generic_local.sbdm", GENERIC_SBDM_SHA256, "shipped SBDV2 model")
    ch = changed_tracked_files()
    if ch:
        raise RuntimeError(f"protected files changed {where}: {ch[:10]}")
    return dict(where=where, b3_sha256=b3, tracked_files_changed=0 if ch is not None else "git not available")


def check_pins():
    from importlib.metadata import version
    bad = {k: version(k) for k, want in PINS.items() if version(k) != want}
    if bad:
        raise RuntimeError(f"the frozen models need {PINS}; found {bad}. Install the pins and restart the runtime.")
    return dict(PINS)


def scratch():
    p = Path(os.environ.get("SBD_CACHE", Path(tempfile.gettempdir()) / "sbd_cache")) / "cross_dataset"
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path, obj):
    from r2lab.common import jsonable
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(jsonable(obj), indent=1)); os.replace(tmp, path)
    return path
