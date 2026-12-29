# Where does a gradual transition start and end?

The detectors of this project find most transitions, but the start and the end of long ones are badly placed. On RAI, for example, AutoShot finds 84% of the official graduals with 6 or more
frames, and its spans overlap them by 2% on average. This folder tests how much of that can be repaired, and how well people themselves agree on start and end.

**Status: the notebooks are ready and tested on small data. No result on the full data exists yet.**

## Run order

| Notebook | Runtime | Does | Answers |
|---|---|---|---|
| [01](notebooks/01_StartEnd_Simple_Methods.ipynb) | GPU | four training-free ways to place start and end, on SHOT200, RAI and BBC | How far do simple means get? |
| [02](notebooks/02_Look_at_Errors_and_Labelling_Pages.ipynb) | CPU | contact sheets of shared errors, and web pages on which two people mark start and end | What do the errors look like? |
| [03](notebooks/03_StartEnd_Small_Network.ipynb) | GPU, after 01 | trains a small network that only places start and end, with a go/no-go rule | Is a trained model worth it? |
| [04](notebooks/04_Agreement_Between_People.ipynb) | CPU, after the labelling | agreement between people, and labels and methods against people | What is the best that can be expected? |

01 and 02 do not depend on each other. Outputs go to `MyDrive/SBD_StartEnd_Study/`. All four need the Drive caches of `research/cross_dataset_eval` (its notebooks 02 and 03). They stop with a clear
message if one is missing, and continue after a disconnect. Nothing is written to the repository, and no video frame or label may be committed to it.

## Protocol, written before the runs

1. **Data roles.** SHOT200 (191 videos) is for development: every setting and every choice between versions is made there. RAI (10 videos) and BBC (11 episodes) are only evaluated. No other data is used.
2. **Decisions stay fixed.** A span method receives the accepted cuts of a detector and may only move their ends (`se_spans.respan`), so it cannot win by adding or dropping cuts.
3. **Main number.** Mean IoU over all official graduals with at least 6 frames between the two shots. A missed transition counts 0. Reported next to it: point-wise F1 (unchanged scorer), IoU of the found ones,
   median start and end error, results by length, and the share of hard cuts that stay sharp.
4. **Uncertainty.** 95% intervals from resampling whole videos (source groups on SHOT200), 10,000 times.
5. **Settings.** Each simple method has one setting, chosen on SHOT200 by the average of gradual IoU and hard-cut IoU. SHOT200 rows use a setting chosen on the other four fifths of the source groups.
6. **Network.** Three versions, three seeds each. 20% of the SHOT200 source groups are held back from training and choose the version. The decision rule for RAI and BBC is **GO** only if, on both, the 95% interval
   of the gain over the best simple method lies above 0, F1 falls by at most 0.002, and at least 95% of the hard cuts stay sharp. Otherwise the network is a negative result and is reported as one.
7. **Labelling.** 120 official graduals (60 per data set, spread over lengths and videos), 28 false cuts shared by all detectors, 16 transitions that only TransVLM's labels contain, 20 hard cuts, and 18 repeats.
   BBC clips come from episodes 1, 2, 8, 10 and 11, which hold 76 of the 98 long graduals. People see no source, label or detector output, work alone, and follow [RULES.md](RULES.md).
8. **What is already known.** Detector outputs on RAI and BBC and their agreement with the official labels were inspected before this protocol was written, including the fusion baseline. The ramp fit, the many-hot output, the
   network and the human labels were not evaluated on RAI or BBC before.

## Why these methods

- **Many-hot output.** AutoShot was trained with a second output that marks all frames of a transition, an idea from [TransNet V2](https://arxiv.org/abs/2008.04838). The checkpoint contains it; the application ignores it.
- **Ramp fit.** In a dissolve every frame is a mix of the old and the new picture. Projecting the frames on the line between the two clean pictures gives 0, a ramp, then 1. This is the classical production model of a dissolve.
- **Made-up training transitions.** The usual training set-up for shot detection ([Gygli 2017](https://arxiv.org/abs/1705.08214) used dissolves of 3 to 14 frames). RAI and BBC contain much longer ones, up to 317 frames, so version
  *synthetic_long* goes up to 200.
- **Shared false cuts on RAI.** Gygli 2017 reports low precision on the same two RAI videos (archive numbers 25011 and 25012, videos 9 and 10 here) and blames partial changes and animated graphics. Notebook 02 shows them.
- **Agreement between people.** For actions in video, two people agree on start and end with a mean IoU of only about 0.6 to 0.7 ([Sigurdsson et al. 2017](https://arxiv.org/abs/1708.02696)), and clear written rules raise it from 0.63 to
  0.83 ([Moltisanti et al. 2017](https://arxiv.org/abs/1703.09026)). The same question has to be measured for shot transitions, hence the written rules and the repeats.

## Files

- `se_data.py` data access, `se_spans.py` span methods, `se_metrics.py` scores, `se_autoshot.py` both AutoShot outputs
- `se_refiner.py` made-up transitions, network, training
- `se_media.py`, `se_sheets.py`, `se_pick.py`, `se_pack.py`, `labelling_page.html`, `RULES.md` pictures and labelling pages; `se_agree.py` agreement
- `se_colab.py` the steps of the notebooks, `build_notebooks.py` source of the notebooks (edit there, then run it)
- `python -m pytest research/start_end_study/tests` needs torch, einops, pillow and ffmpeg, no data
