"""Writes the three Colab notebooks. Edit the cells here, run ``python build_notebooks.py`` and commit both; a test checks
that the notebooks on disk equal this file's output."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "notebooks"

SETUP = '''
# 1. SETUP. Safe to run again after a disconnect.
import os, subprocess, sys
from pathlib import Path

REPO_URL = "https://github.com/shubhang191/automatic-shot-boundary-detection.git"
REPO_REFS = ["main", "claude/project-thread-46riez"]     # the first one that contains this workspace is used
REPO, SBDV2, TRANSVLM = Path("/content/sbd_repo"), Path("/content/sbdv2_build"), Path("/content/TransVLM")
MYDRIVE = Path("/content/drive/MyDrive")

def sh(cmd):
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True, executable="/bin/bash")
    if r.returncode: raise RuntimeError(f"{cmd}\\n{(r.stdout + r.stderr)[-2500:]}")
    return r.stdout.strip()

from google.colab import drive
drive.mount("/content/drive")

WORK = REPO / "research/cross_dataset_eval"
if not WORK.is_dir():
    sh(f"rm -rf {REPO} && git clone -q {REPO_URL} {REPO}")
    for ref in REPO_REFS:
        try: sh(f"cd {REPO} && git checkout -q --detach origin/{ref}")
        except RuntimeError: continue                     # the branch was deleted after its merge
        if WORK.is_dir(): break
    assert WORK.is_dir(), f"research/cross_dataset_eval was not found on {REPO_REFS}"
print("repository commit", sh(f"cd {REPO} && git rev-parse HEAD"))

# The frozen models were saved with these versions. TransVLM's scorer has no dependencies.
already = "sklearn" in sys.modules
sh(f"{sys.executable} -m pip install -q scikit-learn==1.6.1 joblib==1.4.2 einops ffmpeg-python gdown threadpoolctl")
if already:
    import sklearn
    assert sklearn.__version__ == "1.6.1", "scikit-learn was already loaded: choose Runtime > Restart session, then run all cells again"
if not (TRANSVLM / "evaluation").is_dir():
    sh(f"rm -rf {TRANSVLM} && git clone -q --filter=blob:none --no-checkout https://github.com/heygen-com/TransVLM {TRANSVLM} && cd {TRANSVLM} && git checkout -q 21cf65a")
sh(f"{sys.executable} -m pip install -q --no-deps {TRANSVLM}/evaluation")

# SBDV2 is compiled in a scratch copy, never inside the repository.
if not (SBDV2 / "linux_bin/libsbdv.so").is_file():
    sh(f"rm -rf {SBDV2} && cp -r {REPO}/third_party/sbdv2 {SBDV2} && cd {SBDV2} && OUT=linux_bin bash build.sh")
os.environ["SBDV2_LIB"] = str(SBDV2 / "linux_bin/libsbdv.so"); os.environ["SBD_CACHE"] = "/content/sbd_cache"
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORK))

import xd_env, xd_colab
print(xd_env.check_pins()); print(xd_env.guard("at the start"))
'''

NB1 = [
("md", """# 01. Verify B3 and the frozen X6 on SHOT200

This notebook needs no GPU. It

1. checks the SHA-256 of every SHOT200 input and of the 191 frame caches,
2. reproduces the published **out-of-fold** numbers of B3 (`e04b`, `r04`) exactly,
3. checks the frozen X6 file of the repository, which was fitted on the cached feature values of the published `r04` run,
4. refits X6 on the features computed here and shows how far a refit on this machine moves. This is information, not a test: no benchmark uses the refit.

Notebooks 02 and 03 do not need this notebook. The frozen B3 file is only read. Its SHA-256 is checked at the start and at the end. The sealed 100-video collection is not used anywhere."""),
("code", SETUP),
("code", '''
# 2. DRIVE PATHS. This cell stops if something is missing.
xd_colab.show_paths(
    [("SHOT200 frame caches", MYDRIVE / xd_colab.FRAME_CACHE, True)] +
    [(role, next((MYDRIVE / n for n in names if (MYDRIVE / n).is_file()), MYDRIVE / names[0]), True) for role, names in xd_colab.SHOT200_SOURCES.items()])
'''),
("code", '''
# 3. COPY AND VERIFY THE SHOT200 INPUTS (hashes of 5 files, one digest over 191 frame caches).
xd_colab.stage_shot200(MYDRIVE, "/content/shot200")
import shot200_tables as S
from sbdlab import data
vids, gt = S.videos(), data.load_gt()
assert len(vids) == 191; print(len(vids), "videos")
'''),
("code", '''
# 4. CANDIDATE TABLES (B3's 46 features and the 13 gradual features). Cached per video in /content.
tables = S.build(vids)
print(sum(len(t["ab"]) for t in tables.values()), "candidates")
'''),
("code", '''
# 5. REPRODUCE THE PUBLISHED OUT-OF-FOLD NUMBERS: 10 fold seeds x 5 folds, each fold with its own threshold and span models.
import pandas as pd
got = {"e04b": S.b3_e04b(tables, vids, gt)}; print("e04b B3:", got["e04b"], flush=True)
rows, b3_run = S.b3_x6_r04(tables, vids, gt); got.update(rows)
check = pd.DataFrame(S.compare(got, S.published())); display(check)
if not check[check.block != "B3_X6"].ok.all(): raise RuntimeError("B3 is NOT reproduced exactly.")
print("B3 is reproduced exactly.")
print("The refit of X6 is identical too." if check.ok.all() else
      "The B3_X6 rows are a REFIT on this machine's features and differ from the published ones. The frozen X6 below is not affected.")
'''),
("code", '''
# 6. THE FROZEN X6 OF THE REPOSITORY: hash, provenance, and which features this machine computes differently.
import json, freeze_x6_postprocessor as FZ, x6_postprocessor as X6
frozen, man = X6.load(FZ.COMMITTED); prov = man["provenance"]; want = S.published()["B3_X6"]
assert all(abs(prov["r04_x6_row_on_these_features"][k] - want[k]) <= 1e-5 for k in want), "the frozen X6 does not belong to the published r04 row"
here = S.feature_digests(tables, vids); moved = [k for k in here if here[k] != prov["feature_sha256"][k]]
print(len(here) - len(moved), "of 59 features are bit-identical to the published run. Different here:", moved or "none")
print(json.dumps({k: man[k] for k in ("file", "sha256", "trained_on", "matched_transitions", "frozen_b3_sha256_before", "frozen_b3_sha256_after")}, indent=1))
'''),
("code", '''
# 7. FINAL CHECK AND SUMMARY
print(xd_env.guard("at the end"))
xd_env.write_json(MYDRIVE / "SBD_CrossDataset_Eval/results_shot200/x6_b3_reproduction.json", dict(rows=check.to_dict("records"), features_different_here=moved, x6_sha256=man["sha256"]))
print("Frozen X6:", FZ.COMMITTED); print("SHA-256:  ", man["sha256"]); print("Next: 02_RAI_CrossDataset_Benchmark.ipynb")
'''),
]

LOAD = '''
# 3. LOAD THE BENCHMARK, CHECK AUTOSHOT AGAINST ITS STORED SHOT200 OUTPUT
import numpy as np, pandas as pd, torch
import freeze_x6_postprocessor as FZ, xd_benchmark
assert torch.cuda.is_available(), "choose Runtime > Change runtime type > GPU, then run all cells again"
print(torch.cuda.get_device_name(0), "| torch", torch.__version__)
B = xd_benchmark.Benchmark("{ds}", CACHE, TRANSVLM, scratch="/content/xd_scratch", autoshot_ckpt=xd_colab.autoshot_checkpoint(MYDRIVE, AUTOSHOT_CKPT),
                           omni_ckpt=xd_colab.omni_checkpoint(MYDRIVE, OMNI_V15_CKPT), x6_path=FZ.COMMITTED)
B.verifiers()                                   # every frozen artifact is hash-checked before any inference
xd_colab.stage_shot200(MYDRIVE, "/content/shot200", frames=False)
display(pd.DataFrame(xd_colab.autoshot_parity(B.detector("autoshot"), MYDRIVE)))
'''

PATHS = '''
# 2. DRIVE PATHS. This cell stops if something required is missing.
CACHE = MYDRIVE / "SBD_CrossDataset_Eval/{DS}"
AUTOSHOT_CKPT = None        # None: AutoShotMain/ckpt_0_200_0.pth; or a path relative to MyDrive (the SHA-256 must match)
OMNI_V15_CKPT = None        # None: a matching Drive copy if there is one, else the pinned Hugging Face revision
{extra}xd_colab.show_paths([
    ("AutoShot checkpoint", MYDRIVE / (AUTOSHOT_CKPT or xd_colab.AUTOSHOT_CKPT[0]), True),
    ("SHOT200 frame caches (3 are used for the AutoShot check)", MYDRIVE / xd_colab.FRAME_CACHE, True),
{rows}    ("result cache (created here)", CACHE, False)])
'''

PREDICT = '''
# 6. ALL FROZEN CONFIGURATIONS, then the label alignment gate. No score exists before this gate passes.
P = {}
for v in B.vids:
    P[v] = B.predict(v); print(v, "done,", P[v]["b3"], flush=True)
print("alignment of hard cuts with the largest picture change:", B.check_alignment(P))
'''

SHOW = '''
pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 60)
def show(vids, prefix, title):
    T, notes, files = B.report(P, vids, prefix, title)
    for k in ("point", "paired", "localisation", "x6_effect", "transvlm", "runtime"):
        print(f"\\n{title}: {k}"); display(T[k].round(4))
    print("\\nLimitations:"); [print(" -", n) for n in notes]
    print("\\nFiles:"); [print("  ", f) for f in files]
    return T
'''

FINISH = '''
# {k}. SBDV2 STREAM AND RAM MODE ON THE LONGEST VIDEO, FINAL INTEGRITY CHECK
import json
r = xd_colab.finish(B, P); print(json.dumps(r, indent=1))
assert all(r[m]["exit_code"] == 0 for m in ("ram", "stream")), "the sbdv tool failed on the longest video"
print("same shots as the library:", {{m: r[m]["same_shots"] for m in ("ram", "stream")}})
print(xd_env.guard("at the end"))
print("Results folder:", CACHE / "results")
'''

COMMON_MD = """
Every weight and threshold is frozen from SHOT200. Nothing is fitted or chosen on {ds}. The twelve rows are the eleven requested configurations, with
the `close=3` decoder of TinyCut as row 10b.

The run is resumable: each video's frames and raw detector outputs are saved to `MyDrive/SBD_CrossDataset_Eval/{ds}/` as soon as they exist. After a
disconnect, choose *Run all* again."""

NB2 = [
("md", "# 02. RAI cross-dataset benchmark (10 videos)\n" + COMMON_MD.format(ds="RAI") + """

The official *RAI dataset* zip only contains **scene** annotations. The shot ground truth comes from the authors' other download, the Imagelab Shot Detector package, which
has the same ten videos (byte-identical) with one shot file each. Two typing errors in those files are corrected and eight empty shots in video 1 are removed; the exact rows are in
`xd_labels.py` and in every result JSON. The labels are then compared with TransVLM's and with the pictures, and the notebook stops if they do not line up."""),
("code", SETUP),
("code", PATHS.format(DS="RAI", extra="", rows='    ("RAI package placed by hand (only if the automatic download fails)", CACHE / "ShotDetector.zip", False),\n')),
("code", LOAD.format(ds="rai")),
("code", '''
# 4. RAI VIDEOS AND OFFICIAL SHOT LABELS
videos, summary = xd_colab.stage_rai(B, CACHE); display(summary); print(B.gates)
'''),
("code", '''
# 5. BASE DETECTORS, once per video
import time
for v in B.vids:
    t = time.time(); done = B.run_base(v, lambda: (videos[v], False)); print(v, "computed" if done else "already cached", done, f"{time.time() - t:.0f} s", flush=True)
'''),
("code", PREDICT),
("code", "\n# 7. TABLES (CSV, JSON and LaTeX go to the results folder)" + SHOW + '''
T = show(B.vids, "rai_all10", "RAI, 10 videos")
'''),
("code", FINISH.format(k=8)),
]

NB3 = [
("md", "# 03. BBC Planet Earth cross-dataset benchmark (11 episodes)\n" + COMMON_MD.format(ds="BBC") + """

Episodes are processed one at a time: download from Zenodo, md5 check, decode, detect, save, delete the temporary MP4.

Two tables are reported separately: **all 11 episodes** and **episodes 2, 10 and 11**. The older TriCut+BBC model was trained on episodes 1 and 3 to 8 and validated on 9, so
only 2, 10 and 11 are clean for it. The training videos of the shipped Clean TinyCut S are not documented in the repository."""),
("code", SETUP),
("code", PATHS.format(DS="BBC", extra='BBC_GT = MYDRIVE / "OmniShotCut/BBC_dataset/ground_truth"\nBBC_VIDEOS = MYDRIVE / "OmniShotCut/BBC_dataset/videos"      # bbc_01.mp4 ... are reused if their md5 matches\n',
                      rows='    ("BBC shot labels (11 .txt files)", BBC_GT, True), ("BBC videos already in Drive", BBC_VIDEOS / "bbc_01.mp4", False),\n')),
("code", LOAD.format(ds="bbc")),
("code", '''
# 4. OFFICIAL SHOT LABELS (md5-checked against the Zenodo record)
import xd_labels, xd_media
gt, info = xd_labels.load_bbc(BBC_GT); display(B.set_labels(gt, info)); print(B.gates)
'''),
("code", '''
# 5. BASE DETECTORS, one episode at a time
import time
for v in B.vids:
    e = int(v[-2:]); t = time.time()
    done = B.run_base(v, lambda: xd_media.bbc_video(e, "/content/xd_scratch", BBC_VIDEOS / f"{v}.mp4"))
    B.release_local(v); print(v, "computed" if done else "already cached", done, f"{time.time() - t:.0f} s", flush=True)
'''),
("code", PREDICT.replace("print(v, \"done,\"", "B.release_local(v); print(v, \"done,\"")),
("code", "\n# 7. TABLES FOR ALL 11 EPISODES (CSV, JSON and LaTeX go to the results folder)" + SHOW + '''
T11 = show(B.vids, "bbc_all11", "BBC, all 11 episodes")
'''),
("code", '''
# 8. TABLES FOR EPISODES 2, 10 AND 11 ONLY. Three units: read the intervals and p values as descriptive.
T3 = show(["bbc_02", "bbc_10", "bbc_11"], "bbc_eps_2_10_11", "BBC, episodes 2, 10 and 11")
print("An earlier project notebook counted TP/FP/FN 1138/33/83 for AutoShot Raw and 1186/59/35 for OmniShotCut v1.5 Raw on these three episodes.")
'''),
("code", FINISH.format(k=9)),
]

NOTEBOOKS = {"01_Freeze_X6_and_Verify_B3_X6_SHOT200.ipynb": (NB1, False), "02_RAI_CrossDataset_Benchmark.ipynb": (NB2, True), "03_BBC_CrossDataset_Benchmark.ipynb": (NB3, True)}


def render(cells, gpu):
    out = []
    for kind, src in cells:
        lines = src.strip("\n").splitlines(keepends=True)
        out.append(dict(cell_type="markdown", metadata={}, source=lines) if kind == "md" else dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=lines))
    meta = dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python"), colab=dict(provenance=[], **(dict(gpuType="T4") if gpu else {})))
    if gpu: meta["accelerator"] = "GPU"
    return json.dumps(dict(cells=out, metadata=meta, nbformat=4, nbformat_minor=4), indent=1, ensure_ascii=False) + "\n"


def main():
    OUT.mkdir(exist_ok=True)
    for name, (cells, gpu) in NOTEBOOKS.items(): (OUT / name).write_text(render(cells, gpu), encoding="utf-8")


if __name__ == "__main__":
    main()
