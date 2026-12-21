"""E07: Do SHOT200 videos share footage (exact duplicates, re-uploads, common intros or logos)?

Video-level grouping only prevents leakage if videos in different folds are independent. File hashes find exact copies;
this looks for near-identical FRAMES across videos using the 48x27 caches: every 5th frame becomes a 12x7 grey signature
(zero mean, unit norm); flat frames (fades, black, white) are skipped because they match everything. Two frames are a
match when their signatures have cosine >= 0.97 AND their raw 48x27 grey frames differ by at most 6/255 on average.
Video pairs with several matched frames are reported for manual inspection; they are candidate source groups.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sbdlab import data

OUT = Path(__file__).resolve().parents[1] / "results"
STEP, COS, L1 = 5, 0.97, 6.0


def signatures(fr):
    g = fr[::STEP].astype(np.float32).mean(-1)                       # (n, 27, 48) grey
    small = g[:, :24, :].reshape(len(g), 6, 4, 12, 4).mean((2, 4))   # 6x12 blocks (drops the last 3 rows)
    flat = g.reshape(len(g), -1).std(1) < 12
    s = small.reshape(len(g), -1); s = s - s.mean(1, keepdims=True); s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-6
    return s[~flat], g[~flat].reshape((~flat).sum(), -1), np.where(~flat)[0] * STEP


def main():
    gt = data.load_gt(); vids = [v for v in sorted(gt) if data.has_frames(v)]
    S, G, owner, pos = [], [], [], []
    for i, v in enumerate(vids):
        s, g, p = signatures(data.load_frames(v, mmap=False))
        S.append(s.astype(np.float32)); G.append(g.astype(np.uint8)); owner += [i] * len(s); pos += list(p)
    S = np.concatenate(S); G = np.concatenate(G); owner = np.array(owner); pos = np.array(pos)
    print("signatures", len(S), flush=True)
    pairs = {}
    for s0 in range(0, len(S), 2048):
        sim = S[s0:s0 + 2048] @ S.T
        r, c = np.where(sim >= COS)
        r = r + s0; keep = owner[r] < owner[c]; r, c = r[keep], c[keep]
        if not len(r): continue
        l1 = np.abs(G[r].astype(np.int16) - G[c].astype(np.int16)).mean(1); ok = l1 <= L1
        for a, b in zip(r[ok], c[ok]):
            pairs.setdefault((owner[a], owner[b]), set()).add((int(pos[a]), int(pos[b])))
    n_sig = np.bincount(owner, minlength=len(vids))
    rows = []
    for (i, j), m in pairs.items():
        ma = len({a for a, _ in m}); mb = len({b for _, b in m})
        rows.append(dict(video_a=vids[i], video_b=vids[j], matched_frames_a=ma, matched_frames_b=mb,
                         share_of_a=ma / max(n_sig[i], 1), share_of_b=mb / max(n_sig[j], 1),
                         example_frames=json.dumps(sorted(m)[:3])))
    df = pd.DataFrame(rows).sort_values(["matched_frames_a"], ascending=False) if rows else pd.DataFrame()
    df.to_csv(OUT / "e07_shared_footage_pairs.csv", index=False)
    strong = df[(df.matched_frames_a >= 3) & (df.matched_frames_b >= 3)] if len(df) else df
    # connected components of strong pairs = candidate source groups
    parent = {v: v for v in vids}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in zip(strong.video_a, strong.video_b): parent[find(a)] = find(b)
    comps = {}
    for v in vids: comps.setdefault(find(v), []).append(v)
    groups = [sorted(c) for c in comps.values() if len(c) > 1]
    json.dump(dict(videos=len(vids), signatures=int(len(S)), step=STEP, cos=COS, l1=L1, pairs_any_match=int(len(df)),
                   pairs_strong=int(len(strong)), candidate_groups=groups), open(OUT / "e07_shared_footage_groups.json", "w"), indent=1)
    pd.set_option("display.width", 250); print(df.head(25).to_string()); print("strong pairs", len(strong), "groups", groups)


if __name__ == "__main__":
    main()
