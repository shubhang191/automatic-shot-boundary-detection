"""Score prediction files against SEALED held-out labels exactly once, following a pre-registered protocol.

It never runs a detector: predictions are files written by the frozen run (one JSON per mode and video:
{"video_id": ..., "mode": ..., "scenes": [[start, end], ...]}). The protocol JSON names the modes, the primary endpoint,
the paired comparisons, the bootstrap settings and the source groups (videos from one source are one resampling unit).

  python -m heldout_tools.evaluate_sealed --seal seal.json --labels labels/ADJ --predictions preds/ --protocol protocol.json --out results/
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbdlab import scoring, stats
from heldout_tools import labels as L, seal as S


def load_predictions(folder, modes, videos):
    P = {m: {} for m in modes}
    for p in sorted(Path(folder).glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d["mode"] in P: P[d["mode"]][d["video_id"]] = np.asarray(d["scenes"], np.int64).reshape(-1, 2)
    for m in modes:
        missing = sorted(set(videos) - set(P[m]))
        if missing: raise ValueError(f"mode {m}: no prediction for {len(missing)} videos, e.g. {missing[:3]} (a failed video must still be reported)")
    return P


def evaluate(seal_path, labels_dir, pred_dir, protocol_path):
    seal = S.verify(seal_path, labels_dir)
    proto = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    if seal.get("protocol_sha256") and seal["protocol_sha256"] != S.sha256(protocol_path):
        raise RuntimeError("protocol file differs from the sealed protocol")
    labs = L.load_dir(labels_dir, "ADJ"); vids = sorted(labs)
    groups = {v: v for v in vids}
    for g in proto.get("source_groups", []):
        for v in g: groups[v] = min(g)
    P = load_predictions(pred_dir, proto["modes"], vids)
    per = {m: {} for m in proto["modes"]}; kinds = {m: {"hard": [0, 0], "gradual": [0, 0]} for m in proto["modes"]}
    for m in proto["modes"]:
        for v in vids:
            lab = labs[v]; pred = P[m][v]
            if pred[0][0] != 0 or pred[-1][1] != lab["num_frames"] - 1:
                raise ValueError(f"{m}/{v}: predicted scenes do not span the canonical video (0..{lab['num_frames'] - 1})")
            per[m][v] = scoring.count_with_ignore(L.scenes(lab), pred, lab.get("ignore", []))
            ig = lab.get("ignore", []); gb = L.boundaries(lab)
            keep = [i for i, x in enumerate(gb) if not scoring.boundary_ignored(*x, ig)]
            _, hit = scoring.match_transitions(scoring._trans(L.scenes(lab))[keep],
                                               scoring._trans(pred)[[i for i, x in enumerate(scoring.bounds_of_scenes(pred)) if not scoring.boundary_ignored(*x, ig)]])
            for i, h in zip(keep, hit):
                k = "hard" if gb[i][1] == gb[i][0] + 1 else "gradual"; kinds[m][k][0] += int(h); kinds[m][k][1] += 1
    bs = proto.get("bootstrap", dict(resamples=5000, seed=20261221))
    modes = []
    for m in proto["modes"]:
        c = sum(per[m].values()); p, r, f = scoring.prf(c); f_, lo, hi = stats.bootstrap_ci(per[m], groups, bs["resamples"], bs["seed"])
        modes.append(dict(mode=m, TP=int(c[0]), FP=int(c[1]), FN=int(c[2]), precision=p, recall=r, f1=f, f1_ci_low=lo, f1_ci_high=hi,
                          hard_recall=kinds[m]["hard"][0] / max(kinds[m]["hard"][1], 1), gradual_recall=kinds[m]["gradual"][0] / max(kinds[m]["gradual"][1], 1)))
    comps = [dict(a=a, b=b, role=role, **stats.paired_bootstrap(per[a], per[b], groups, bs["resamples"], bs["seed"]))
             for a, b, role in [(c["a"], c["b"], c.get("role", "secondary")) for c in proto.get("comparisons", [])]]
    return dict(seal=seal["labels_combined_sha256"], videos=len(vids), source_groups=len(set(groups.values())), modes=modes,
                comparisons=comps, primary=proto.get("primary")), per


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("--seal", "--labels", "--predictions", "--protocol", "--out"): ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)          # never overwrite an earlier scoring run
    rep, per = evaluate(a.seal, a.labels, a.predictions, a.protocol)
    (out / "heldout_results.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    with open(out / "heldout_per_video.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["mode", "video_id", "TP", "FP", "FN"])
        for m, d in per.items():
            for v, c in sorted(d.items()): w.writerow([m, v, *map(int, c)])
    for r in rep["modes"]: print(f"{r['mode']:>24}  F1 {r['f1']:.4f} [{r['f1_ci_low']:.4f}, {r['f1_ci_high']:.4f}]")


if __name__ == "__main__":
    main()
