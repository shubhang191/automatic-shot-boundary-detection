"""Inter-annotator agreement and an adjudication worksheet.

Annotator A is scored against annotator B with the official scorer (2-frame tolerance), ignoring boundaries inside the
UNION of both annotators' ignore spans. Agreement is symmetric in F1. Every boundary that only one annotator marked, and
every matched pair whose positions differ, goes to the worksheet for the adjudicator.

  python -m heldout_tools.agreement --a labels/A --b labels/B --report agreement.json --worksheet adjudication.csv
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbdlab import scoring
from heldout_tools import labels as L


def compare(a, b, tol=2):
    if a["video_id"] != b["video_id"] or a["num_frames"] != b["num_frames"] or a["canonical_sha256"] != b["canonical_sha256"]:
        raise ValueError(f"{a['video_id']}: the two label files do not describe the same canonical video")
    ig = sorted([tuple(x) for x in a.get("ignore", [])] + [tuple(x) for x in b.get("ignore", [])])
    ba = [x for x in L.boundaries(a) if not scoring.boundary_ignored(*x, ig)]
    bb = [x for x in L.boundaries(b) if not scoring.boundary_ignored(*x, ig)]
    ta = scoring._trans(L.scenes(a), tol); tb = scoring._trans(L.scenes(b), tol)
    ka = [i for i, x in enumerate(L.boundaries(a)) if not scoring.boundary_ignored(*x, ig)]
    kb = [i for i, x in enumerate(L.boundaries(b)) if not scoring.boundary_ignored(*x, ig)]
    b_tp, a_hit = scoring.match_transitions(ta[ka], tb[kb])
    tp = int(b_tp.sum()); c = np.array([tp, len(bb) - tp, len(ba) - tp])
    kind = lambda x: "hard" if x[1] == x[0] + 1 else "gradual"
    rows = [dict(video_id=a["video_id"], issue="only A", a_boundary=f"{x[0]}-{x[1]}", b_boundary="", kind=kind(x)) for x, h in zip(ba, a_hit) if not h]
    rows += [dict(video_id=a["video_id"], issue="only B", a_boundary="", b_boundary=f"{x[0]}-{x[1]}", kind=kind(x)) for x, h in zip(bb, b_tp) if not h]
    # matched pairs (same order as the official loop) whose positions differ
    ia = [i for i, h in enumerate(a_hit) if h]; ib = [j for j, h in enumerate(b_tp) if h]
    for i, j in zip(ia, ib):
        if ba[i] != bb[j]:
            rows.append(dict(video_id=a["video_id"], issue="position differs", a_boundary=f"{ba[i][0]}-{ba[i][1]}", b_boundary=f"{bb[j][0]}-{bb[j][1]}", kind=kind(ba[i])))
    hard_a = [kind(x) == "hard" for x in ba]
    by_kind = {k: dict(A_boundaries=int(sum((kind(x) == k) for x in ba)), found_by_B=int(sum(h for x, h in zip(ba, a_hit) if kind(x) == k))) for k in ("hard", "gradual")}
    return dict(video_id=a["video_id"], counts=c.tolist(), f1=scoring.f1(c), by_kind_of_A=by_kind, ignored_spans=len(ig)), rows


def run(dir_a, dir_b, tol=2):
    A = L.load_dir(dir_a, "A"); B = L.load_dir(dir_b, "B")
    if set(A) != set(B): raise ValueError(f"videos labelled by only one annotator: {sorted(set(A) ^ set(B))}")
    per, rows = [], []
    for v in sorted(A):
        r, w = compare(A[v], B[v], tol); per.append(r); rows += w
    c = np.sum([r["counts"] for r in per], 0)
    kinds = {k: dict(A_boundaries=sum(r["by_kind_of_A"][k]["A_boundaries"] for r in per), found_by_B=sum(r["by_kind_of_A"][k]["found_by_B"] for r in per)) for k in ("hard", "gradual")}
    for k in kinds: kinds[k]["agreement_recall"] = kinds[k]["found_by_B"] / max(kinds[k]["A_boundaries"], 1)
    return dict(videos=len(per), counts_B_vs_A=c.tolist(), agreement_f1=scoring.f1(c), by_kind=kinds, target_f1=0.95, per_video=per), rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--report", required=True); ap.add_argument("--worksheet", required=True); ap.add_argument("--tol", type=int, default=2)
    a = ap.parse_args(argv)
    rep, rows = run(a.a, a.b, a.tol)
    Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    with open(a.worksheet, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "issue", "a_boundary", "b_boundary", "kind", "decision", "final_boundary", "note"])
        w.writeheader(); [w.writerow(r) for r in rows]
    print(f"agreement F1 {rep['agreement_f1']:.4f} over {rep['videos']} videos; {len(rows)} items to adjudicate")


if __name__ == "__main__":
    main()
