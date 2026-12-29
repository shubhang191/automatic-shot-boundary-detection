"""Writes the four Colab notebooks. Edit the cells here, run ``python build_notebooks.py`` and commit both; a test checks that
the notebooks on disk equal this file's output."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "notebooks"

SETUP = '''
# 1. SETUP. Safe to run again after a disconnect.
import os, subprocess, sys, json
from pathlib import Path

REPO_URL = "https://github.com/shubhang191/automatic-shot-boundary-detection.git"
REPO_REFS = ["main", "claude/project-thread-dsgtpi"]     # the first one that contains this workspace is used
REPO, TRANSVLM, SCRATCH = Path("/content/sbd_repo"), Path("/content/TransVLM"), Path("/content/se_scratch")
MYDRIVE = Path("/content/drive/MyDrive"); WORK = REPO / "research/start_end_study"; SCRATCH.mkdir(exist_ok=True)

def sh(cmd):
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True, executable="/bin/bash")
    if r.returncode: raise RuntimeError(f"{cmd}\\n{(r.stdout + r.stderr)[-2500:]}")
    return r.stdout.strip()

from google.colab import drive
drive.mount("/content/drive")

if not WORK.is_dir():
    sh(f"rm -rf {REPO} && git clone -q {REPO_URL} {REPO}")
    for ref in REPO_REFS:
        try: sh(f"cd {REPO} && git checkout -q --detach origin/{ref}")
        except RuntimeError: continue                     # the branch was deleted after its merge
        if WORK.is_dir(): break
    assert WORK.is_dir(), f"research/start_end_study was not found on {REPO_REFS}"
print("repository commit", sh(f"cd {REPO} && git rev-parse HEAD"))
sh(f"{sys.executable} -m pip install -q einops ffmpeg-python gdown")
if not (TRANSVLM / "benchmark/labels").is_dir():
    sh(f"rm -rf {TRANSVLM} && git clone -q --filter=blob:none --no-checkout https://github.com/heygen-com/TransVLM {TRANSVLM} && cd {TRANSVLM} && git checkout -q 21cf65a -- benchmark/labels")

sys.dont_write_bytecode = True
sys.path.insert(0, str(WORK))
import numpy as np, pandas as pd
import se_colab as SC, se_data, xd_colab
from se_data import AUTOSHOT, OMNI, xd_env
print(xd_env.guard("at the start"))
pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_colwidth", 60)
'''

PATHS = '''
# 2. DRIVE PATHS. This cell stops if something required is missing.
OUT = SC.out_dir(MYDRIVE)
xd_colab.show_paths([
{rows}    ("output folder of this study", OUT, False)])
'''
ROW_SHOT = '    ("SHOT200 frame caches", MYDRIVE / xd_colab.FRAME_CACHE, True),\n'
ROW_CKPT = '    ("AutoShot checkpoint", MYDRIVE / xd_colab.AUTOSHOT_CKPT[0], True),\n'
ROW_XD = '    ("RAI cache (cross-dataset notebook 02)", MYDRIVE / SC.EVAL / "RAI/videos", True),\n    ("BBC cache (cross-dataset notebook 03)", MYDRIVE / SC.EVAL / "BBC/videos", True),\n'
ROW_01 = '    ("spans of notebook 01", OUT / "01_spans/rai.json", True),\n'
GPU = '''import torch
assert torch.cuda.is_available(), "choose Runtime > Change runtime type > T4 GPU, then run all cells again"
print(torch.cuda.get_device_name(0), "| torch", torch.__version__)
'''

NB1 = [
("md", """# 01. How well can the start and the end be placed without any training?

**Question.** AutoShot finds most transitions but gives them almost no length. How much of that can be repaired with simple means?

Every method below keeps **the same cuts** and only changes where they start and end:

| Method | Idea |
|---|---|
| lower threshold | take more of AutoShot's own curve around the cut |
| many-hot output | AutoShot has a second output, trained to mark *all* frames of a transition. The application never used it |
| OmniShotCut span (fusion) | AutoShot decides, OmniShotCut supplies the start and the end |
| ramp fit | a classical formula: in a dissolve the picture moves on a straight line from the old one to the new one |

**Rules fixed before the run.** Each method has one setting. It is chosen on SHOT200 only (for the SHOT200 rows on the other videos only). RAI and BBC are used once, with nothing chosen on them.
Main number: mean IoU over all official graduals with 6 or more frames, where a missed transition counts 0.

**Needs** a GPU (T4). About 40 minutes: AutoShot alone needed 20 minutes for BBC in the earlier run. After a disconnect, choose *Run all* again. It continues where it stopped."""),
("code", SETUP),
("code", PATHS.format(rows=ROW_SHOT + ROW_CKPT + ROW_XD)),
("code", '''
# 3. LOAD THE SAVED DATA OF THE EARLIER RUNS
''' + GPU + '''D = SC.load_all(MYDRIVE, TRANSVLM, SCRATCH)
'''),
("code", '''
# 4. AUTOSHOT WITH BOTH OUTPUTS (saved per video in Drive)
import xd_detectors
det = xd_detectors.AutoShot(xd_colab.autoshot_checkpoint(MYDRIVE))
H = SC.heads(D, det, OUT / "01_autoshot_heads")
'''),
("code", '''
# 5. ALL TRAINING-FREE METHODS
R, info = SC.span_methods(D, H)
for n, r in R.items(): SC.save_scenes(OUT / f"01_spans/{n}.json", r)
best, scores = SC.strongest_simple(D, R)
info["strongest_simple_method_on_shot200"] = best; info["shot200_scores"] = scores; xd_env.write_json(OUT / "01_info.json", info)
print("settings chosen on SHOT200:", {x["method"]: x["setting"] for x in info.values() if isinstance(x, dict) and "setting" in x})
print("strongest simple method on SHOT200 (the one to beat in notebook 03):", best)
'''),
("code", '''
# 6. TABLES. IoU_all is the main number.
FUSION = "AutoShot, OmniShotCut span (fusion)"
T = SC.report(D, R, SC.out_dir(MYDRIVE, "01_tables"), "01", ref=FUSION)
for n in T:
    print(f"\\n===== {n.upper()}"); display(T[n]["main"].round(3))
    print("mean IoU by length of the official transition (missed = 0)"); display(T[n]["by_length"].round(2))
    print("difference to the fusion baseline with a 95% interval over videos"); display(T[n]["against_reference"].round(3))
'''),
("code", '''
# 7. ONE PICTURE
import matplotlib.pyplot as plt
show = ["AutoShot own span", "AutoShot, many-hot output", "AutoShot, ramp fit", FUSION, "TransVLM labels (another set of human labels)"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, n in zip(ax, T):
    b = T[n]["by_length"]
    for m, st in zip(show, ("o-", "s-", "^-", "D-", "k--")): a.plot(range(len(b)), b[m], st, label=m)
    a.set_xticks(range(len(b)), [f"{i}\\n(n={int(k)})" for i, k in zip(b.index, b.events)]); a.set_title(n.upper()); a.set_xlabel("frames between the two shots"); a.grid(alpha=.3)
ax[0].set_ylabel("mean IoU (missed = 0)"); ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "01_tables/01_iou_by_length.png", dpi=150); plt.show()
print(xd_env.guard("at the end")); print("Results:", OUT / "01_tables")
'''),
]

NB2 = [
("md", """# 02. Look at the errors, and make the labelling pages

**Part A: pictures of the errors.** Contact sheets for five groups: false cuts that all detectors share on RAI and on BBC, long transitions that all detectors miss, BBC episode 8 where
AutoShot misses many transitions, and the transitions where the two label sets differ most.

**Part B: the labelling pages.** About 200 short clips (180 moments, 18 of them shown twice) as web pages that open in Chrome. Two people mark the start and the end of each transition on
their own. The pages do not show which data set a clip comes from, what the official label says, or what a detector says.

The choice of clips is random with a fixed seed. **Do not open `key.json`** before all pages are done.

**Needs** no GPU. It downloads the RAI package (0.6 GB) and up to five BBC episodes (0.4 GB each) unless they are in Drive, one at a time. My
estimate is 30 to 60 minutes, depending on the download speed. It continues after a disconnect. Marking all clips takes one person about two hours (also an estimate); you can stop after any clip."""),
("code", SETUP),
("code", PATHS.format(rows=ROW_XD + '    ("BBC videos already in Drive", MYDRIVE / "OmniShotCut/BBC_dataset/videos/bbc_01.mp4", False),\n')),
("code", '''
# 3. LOAD THE SAVED RESULTS AND CHOOSE THE CLIPS
import se_pick
D = SC.load_all(MYDRIVE, TRANSVLM, SCRATCH, names=("rai", "bbc"))
D["bbc"] = D["bbc"].subset([f"bbc_{e:02d}" for e in se_pick.BBC_EPISODES])
groups = se_pick.error_groups(D["rai"], D["bbc"]); items = se_pick.pack_items(D["rai"], D["bbc"])
n_of = lambda ds, v: D[ds].n(v)
print({k: len(v) for k, v in groups.items()}); print(len(items), "clips for the labelling pages")
'''),
("code", '''
# 4. PICTURES FROM THE ORIGINAL VIDEOS (saved per video in Drive)
import xd_media
W = SC.wanted_frames(groups, items, n_of); rai = {}
def video_of(ds, v):
    if ds == "rai":
        if not rai: rai.update(SC.rai_videos(MYDRIVE / SC.EVAL / "RAI", SCRATCH))
        return rai[v], False
    return xd_media.bbc_video(int(v[-2:]), SCRATCH, MYDRIVE / f"OmniShotCut/BBC_dataset/videos/{v}.mp4")
pics = SC.collect(D, W, video_of, SC.out_dir(MYDRIVE, "02_pictures"))
'''),
("code", '''
# 5. PART A: CONTACT SHEETS
import se_sheets
from IPython.display import Image as Show
sheet_files = {k: se_sheets.sheets(k, ev, pics, n_of, OUT / "02_error_sheets") for k, ev in groups.items() if ev}
xd_env.write_json(OUT / "02_error_sheets/events.json", groups)
for k, f in sheet_files.items(): print(k, len(f), "sheets"); display(Show(filename=str(f[0]), width=1100))
'''),
("code", '''
# 6. PART B: LABELLING PAGES
import se_pack
files, pack_zip = se_pack.build(items, pics, OUT / "02_labelling")
SC.out_dir(MYDRIVE, "02_labelling", "answers")
print(len(files), "pages,", round(pack_zip.stat().st_size / 1e6), "MB:", pack_zip)
print("""
What to do now
1. In Drive open SBD_StartEnd_Study/02_labelling, download labelling_pages.zip and unzip it.
2. Read RULES.md. Open page_01.html in Chrome, choose your code (A) at the top right, and work through the 20 clips.
3. Press "Download answers" at the end of each page. Put the files into SBD_StartEnd_Study/02_labelling/answers.
4. The second person does the same with code B, alone. Nobody opens key.json before both are finished.
5. Then run notebook 04.""")
'''),
]

NB3 = [
("md", """# 03. Can a small trained network place start and end better?

**Question.** Is a small network that only places the start and the end worth building on, or are the simple methods of notebook 01 just as good?

The network (about 0.3 million parameters) sees 320 small frames around an accepted cut. It never adds or removes a cut. It learns from transitions that are made on the fly out of clean SHOT200
shots, in three versions:

| Version | Training transitions |
|---|---|
| synthetic_short | made up, up to 45 frames long |
| synthetic_long | made up, up to 200 frames long |
| synthetic_long_plus_real | half made up, half real SHOT200 transitions |

**Rules fixed before the run**
1. 20% of the SHOT200 videos (whole source groups) are held back from training. They choose the version. RAI and BBC choose nothing.
2. The chosen version (three training runs combined) is compared with the simple method that was best on SHOT200 in notebook 01 (graduals and hard cuts weighted equally).
3. **GO** only if on RAI **and** on BBC the 95% interval of the IoU gain lies above 0, F1 falls by no more than 0.002, and at least 95% of the hard cuts stay sharp. Otherwise **NO-GO**, and the
   network is reported as a negative result.

**Needs** a GPU (T4) and the output of notebook 01. My estimate is 45 to 75 minutes for nine training runs plus the evaluation. The first run prints its own estimate. Finished models are kept in Drive."""),
("code", SETUP),
("code", PATHS.format(rows=ROW_SHOT + ROW_XD + ROW_01)),
("code", '''
# 3. LOAD DATA AND THE RESULTS OF NOTEBOOK 01
''' + GPU + '''import se_refiner as RF
D = SC.load_all(MYDRIVE, TRANSVLM, SCRATCH); sh200 = D["shot200"]
R1 = {n: SC.load_scenes(OUT / f"01_spans/{n}.json") for n in D}; REF = json.loads((OUT / "01_info.json").read_text())["strongest_simple_method_on_shot200"]
train_v, held_v = RF.split_dev(sh200); D["shot200_held_back"] = sh200.subset(held_v); D.pop("shot200"); R1["shot200_held_back"] = R1.pop("shot200")
bank = RF.Bank(sh200, train_v, "cuda")
print(len(train_v), "training videos,", len(held_v), "held back;", len(bank.shots), "clean shots,", len(bank.real), "real transitions; network with", RF.n_params(RF.Refiner()), "parameters")
print("method to beat:", REF)
'''),
("code", '''
# 4. A LOOK AT THE MADE-UP TRANSITIONS (each row is one, from just before to just after)
import matplotlib.pyplot as plt
rng = np.random.default_rng(1); p = RF.plan(bank, 40, rng, 120); x = RF.render(bank, p, rng); pick = [i for i in range(40) if p["m"][i] >= 8][:8]
rows = [np.concatenate([(x[i, int(t)].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8) for t in np.linspace(max(p["a"][i] - 3, 0), min(p["b"][i] + 3, RF.T - 1), 14)], 1) for i in pick]
plt.figure(figsize=(14, 5)); plt.imshow(np.concatenate(rows, 0)); plt.axis("off"); plt.show()
'''),
("code", '''
# 5. NINE TRAINING RUNS (3 versions x 3 seeds). Finished ones are loaded from Drive.
NETS = {arm: [RF.train(bank, arm, seed, OUT / f"03_models/{arm}_seed{seed}.pt", log=lambda *a: print(*a, flush=True))[0] for seed in range(3)] for arm in RF.ARMS}
'''),
("code", '''
# 6. CHOOSE THE VERSION ON THE HELD-BACK SHOT200 VIDEOS. RAI and BBC have not been touched yet.
import se_metrics as M
hb = D["shot200_held_back"]; gt = {v: hb.gt[v] for v in hb.vids}
held_spans = {arm: RF.refine(nets, hb, AUTOSHOT) for arm, nets in NETS.items()}
rows = {arm: dict(M.summary(gt, held_spans[arm]), balanced=M.balanced(M.events(gt, held_spans[arm])), **{f"IoU_all_seed{i}": M.summary(gt, RF.refine(n, hb, AUTOSHOT))["IoU_all"] for i, n in enumerate(nets)}) for arm, nets in NETS.items()}
ref = {v: R1["shot200_held_back"][REF][v] for v in hb.vids}; rows[REF] = dict(M.summary(gt, ref), balanced=M.balanced(M.events(gt, ref))); display(pd.DataFrame(rows).T.round(3))
CHOSEN = max(NETS, key=lambda arm: rows[arm]["balanced"]); xd_env.write_json(OUT / "03_choice.json", dict(chosen=CHOSEN, reference=REF, held_back=held_v, scores=rows))
print("chosen version (best balanced score, graduals and hard cuts weighted equally):", CHOSEN)
'''),
("code", '''
# 7. ONE EVALUATION ON RAI AND BBC
R = {n: {m: {v: s[v] for v in D[n].vids} for m, s in R1[n].items()} for n in D}
for n, ds in D.items():
    for arm, nets in NETS.items(): R[n][f"network, {arm}"] = RF.refine(nets, ds, AUTOSHOT); print(n, arm, "done", flush=True)
    R[n]["OmniShotCut cuts, network"] = RF.refine(NETS[CHOSEN], ds, OMNI)
    SC.save_scenes(OUT / f"03_spans/{n}.json", {m: s for m, s in R[n].items() if "network" in m})
T = SC.report(D, R, SC.out_dir(MYDRIVE, "03_tables"), "03", ref=REF)
for n in T:
    print(f"\\n===== {n.upper()}"); display(T[n]["main"].round(3)); print("mean IoU by length (missed = 0)"); display(T[n]["by_length"].round(2)); print("difference to:", REF); display(T[n]["against_reference"].round(3))
'''),
("code", '''
# 8. GO OR NO-GO, by the rule at the top
new = f"network, {CHOSEN}"
check = {n: dict(low=T[n]["against_reference"].loc[new, "low"], F1=T[n]["main"].loc[new, "F1"], F1_ref=T[n]["main"].loc[REF, "F1"], hard_kept_sharp=T[n]["main"].loc[new, "hard_kept_sharp"]) for n in ("rai", "bbc")}
verdict, why = SC.decision(check); xd_env.write_json(OUT / "03_decision.json", dict(verdict=verdict, reasons=why, chosen=CHOSEN, reference=REF, numbers=check))
print(verdict); [print(" -", w) for w in why]
print(xd_env.guard("at the end")); print("Results:", OUT / "03_tables")
'''),
]

NB4 = [
("md", """# 04. How well do people agree, and how close do detectors come?

**Question.** Nobody can place a start and an end better than two careful people agree with each other. This notebook measures that limit and puts the official labels, the TransVLM labels and every
method of notebooks 01 and 03 next to it.

It reads the answer files in `SBD_StartEnd_Study/02_labelling/answers`. It also works with one person: then it shows how well this person repeats their own answers, and how the labels and methods
compare with them.

**Needs** no GPU, about 2 minutes. Run it when all pages are finished. If you run it earlier, do not change answers afterwards."""),
("code", SETUP),
("code", PATHS.format(rows=ROW_XD + ROW_01 + '    ("answer files", OUT / "02_labelling/answers", True),\n    ("spans of notebook 03 (optional)", OUT / "03_spans/rai.json", False),\n')),
("code", '''
# 3. READ THE ANSWERS
import se_agree as AG
key = json.loads((OUT / "02_labelling/key.json").read_text()); A, unfinished = AG.read_answers(OUT / "02_labelling/answers", key)
print(A.groupby("who").agg(finished_items=("id", "size"), minutes=("seconds", lambda s: round(s.sum() / 60))), "\\nunfinished items in these files:", unfinished, "of", len(key["items"]), "per person")
'''),
("code", '''
# 4. DO PEOPLE SEE A TRANSITION AT ALL? (by where the item came from)
V = AG.verdicts(A); display(V.round(2))
'''),
("code", '''
# 5. AGREEMENT ON START AND END
yes_no, spans = AG.pairs(A); again = AG.repeats(A)
print("two people: is there a transition, and of which type"); display(yes_no.round(3))
print("two people: start and end"); display(spans.round(3)); print("the same person twice"); display(again.round(3))
'''),
("code", '''
# 6. LABELS AND METHODS AGAINST EACH PERSON
D = SC.load_all(MYDRIVE, TRANSVLM, SCRATCH, names=("rai", "bbc"), frames=False)
sources = {"official labels": {n: d.gt for n, d in D.items()}, "TransVLM labels": {n: d.tv for n, d in D.items()}}
for part in ("01_spans", "03_spans"):
    if all((OUT / part / f"{n}.json").is_file() for n in D):
        S = {n: SC.load_scenes(OUT / part / f"{n}.json") for n in D}
        sources.update({m: {n: S[n][m] for n in D} for m in S["rai"] if m in S["bbc"] and not m.startswith("TransVLM")})
C = AG.against(A, sources); display(C.pivot(index="source", columns="person", values="mean_IoU").round(3).sort_values(C.person.iloc[0], ascending=False)); display(C.round(3))
'''),
("code", '''
# 7. SAVE
F = SC.out_dir(MYDRIVE, "04_tables")
for name, d in (("verdicts", V.reset_index()), ("agreement_yes_no", yes_no), ("agreement_spans", spans), ("same_person_again", again), ("against_people", C), ("answers", A)): d.to_csv(F / f"04_{name}.csv", index=False)
print("Results:", F)
'''),
]

NOTEBOOKS = {"01_StartEnd_Simple_Methods.ipynb": (NB1, True), "02_Look_at_Errors_and_Labelling_Pages.ipynb": (NB2, False), "03_StartEnd_Small_Network.ipynb": (NB3, True),
             "04_Agreement_Between_People.ipynb": (NB4, False)}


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
