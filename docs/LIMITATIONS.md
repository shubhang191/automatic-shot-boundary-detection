# Scope and limitations

Read [RESEARCH_RESULTS.md](RESEARCH_RESULTS.md) before interpreting any score.

## Evaluation

* **The historical app table is optimistic.** Its verifier rows are scored on the videos the verifiers were fitted on. Out of fold, about 91% of the AutoShot Python verifier's gain and about 83% of the AutoShot C++ verifier's gain over raw AutoShot disappears.
* **SHOT200 is a development set.** It was reused during research, so even the out-of-fold numbers are not held-out results. It also contains a duplicate video pair and groups of videos sharing footage. No test on newly collected videos has been run.
* **Human labels disagree.** TransVLM's independent re-annotation agrees with the SHOT200 labels at only about F1 0.79.
* **Small benchmarks.** RAI has 10 videos and BBC 11, so intervals are wide.

## Transfer to other footage

* **SHOT200-fitted verifiers do not reliably transfer.** On RAI they lower AutoShot's F1 (not significantly after correction), and on BBC they lower pooled F1 for all three detectors.
* **Gradual transitions are much longer elsewhere.** The median number of frames between the two shots is 3 on SHOT200, 19 on RAI and 40 on BBC. This is a likely, untested, reason for lost verifier recall and for X6 (a research-only boundary step) widening long dissolves too little.
* **Long videos are outside the training range.** Features that describe a whole video and B3's limit of 40 rescue candidates were set on clips of about 1,000 frames. RAI videos have about 15,000 frames and BBC episodes about 73,000.
* **Raw AutoShot misses many cuts on BBC episode 8 (*Ocean Deep*).** It finds 275 of 409. Dark footage is a likely cause but was not tested.
* **TinyCut and BBC.** The training videos of the shipped Clean TinyCut S are not documented, so exposure to BBC cannot be ruled out. Results for episodes 2, 10 and 11 are reported separately.
* **X6 is numerically sensitive.** Refitting it on features computed on a different machine changes its results slightly. The benchmarks use one committed file and never refit.

## Data provenance

Historical Preview lineage is uncertain (its prediction file has no checkpoint hash), and archived frame-count discrepancies and duplicates were investigated, not silently repaired.

## Application

C++ SBDV2 filters existing candidates and cannot recover absent ones. Python rescue and snap can also make mistakes. The UI label Higher Accuracy, Slower describes historical in-sample results, not universal accuracy. Raw/native ranges and half-open/inclusive conventions differ, and Python gradual gaps are deliberately retained. Model, input and CPU limits are enforced. This is an offline application, not certified real-time streaming. No GPU, Linux, macOS, power or embedded-device operation of the app is claimed; only the pinned Windows CPU environment is tested. The research benchmarks ran in Google Colab, which does not validate the app there. No annotated-video renderer exists; the preview is normalized video.
