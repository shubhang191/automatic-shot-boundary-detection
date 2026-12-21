"""E10: How likely is the planned 100-video held-out test to resolve each comparison?

Treats the per-video SHOT200 counts as the population (out-of-fold for every fitted system, seed 0) and simulates held-out
sets of N videos drawn with replacement. For each simulated set the paired video bootstrap (as pre-registered) is run;
"power" is the share of sets whose 95% interval excludes zero in the direction of the SHOT200 estimate.
Assumes new videos resemble SHOT200 and that the out-of-fold effect is the true effect (it may still be optimistic for
arms chosen after looking at SHOT200, e.g. B3)."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sbdlab import data, scoring, paths
import e05_autoshot_decoders as E5

OUT = Path(__file__).resolve().parents[1] / "results"
CACHE = paths.CACHE


def per_video(df, **sel):
    d = df
    for k, v in sel.items(): d = d[d[k] == v]
    return {r.video: np.array([r.TP, r.FP, r.FN]) for r in d.itertuples()}


def power(per_a, per_b, n_videos, sims=400, inner=400, seed=0):
    vids = sorted(per_a); A = np.array([per_a[v] for v in vids], float); B = np.array([per_b[v] for v in vids], float)
    rng = np.random.default_rng(seed); f = lambda s: 2 * s[..., 0] / np.maximum(2 * s[..., 0] + s[..., 1] + s[..., 2], 1)
    sign = np.sign(f(A.sum(0)) - f(B.sum(0))); hits, widths, deltas = 0, [], []
    for _ in range(sims):
        idx = rng.integers(0, len(vids), n_videos); a, b = A[idx], B[idx]
        j = rng.integers(0, n_videos, (inner, n_videos)); d = f(a[j].sum(1)) - f(b[j].sum(1))
        lo, hi = np.percentile(d, [2.5, 97.5]); widths.append((hi - lo) / 2); deltas.append(f(a.sum(0)) - f(b.sum(0)))
        hits += int((lo > 0) if sign > 0 else (hi < 0))
    return dict(power=hits / sims, mean_ci_half_width=float(np.mean(widths)), delta_population=float(f(A.sum(0)) - f(B.sum(0))),
                delta_sd_across_sets=float(np.std(deltas)))


def main():
    gt = data.load_gt(); P = data.load_autoshot_probs()
    e4b = pd.read_csv(CACHE / "e04b_per_video.csv", dtype={"video": str}); e8 = pd.read_csv(CACHE / "e08_per_video_oof.csv", dtype={"video": str})
    vids = sorted(e4b.video.unique()); o15 = data.load_omni("v15")
    raw_as = {v: scoring.count(gt[v], scoring.official_autoshot_scenes(P[v])) for v in vids}
    raw_om = {v: scoring.count(gt[v], scoring.omni_to_gt_format(o15[v]["predicted_ranges"], o15[v]["intra_labels"])) for v in vids}
    hyst = {v: scoring.count(gt[v], E5.dec_hyst(P[v], 0.05, 0.30)) for v in vids}
    a0 = per_video(e4b, arm="A0 idea12 refit (43 Python features)", repeat=0); b3 = per_video(e4b, arm="B3 B1 with event-aware labels", repeat=0)
    om = per_video(e8, grouping="duplicates", detector="omni_v15", repeat=0)
    comps = {"AutoShot_Python vs AutoShot_Raw (planned primary; OOF refit as proxy)": (a0, raw_as),
             "Omni_v15_Python vs Omni_v15_Raw (OOF refit as proxy)": (om, raw_om),
             "B3 rescue verifier vs AutoShot_Raw (exploratory arm)": (b3, raw_as),
             "B3 rescue verifier vs AutoShot_Python (exploratory arm)": (b3, a0),
             "AutoShot hysteresis 0.05/0.30 vs official decoder": (hyst, raw_as)}
    rows = []
    for name, (a, b) in comps.items():
        for n in (50, 100, 150, 200, 300):
            rows.append(dict(comparison=name, n_videos=n, **power(a, b, n)))
        print(name, flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "e10_heldout_power.csv", index=False)
    pd.set_option("display.width", 250); print(df.round(4).to_string())


if __name__ == "__main__":
    main()
