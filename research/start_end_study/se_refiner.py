"""A small network that only places the start and the end of an accepted cut (about 0.3 M parameters, 48x27 frames).

Input: 320 frames around the cut. Output: for every frame, how likely it is the last old frame (start) and the first new
frame (end); the best ordered pair is taken. It never decides whether a cut exists.

Training transitions are made on the fly from clean SHOT200 shots (dissolves, fades through black or white, wipes, pushes and
hard cuts) and, in one arm, mixed with the real SHOT200 transitions. RAI and BBC are never used for training or choices.
"""
import json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from se_data import S, xd_env
import se_spans as SP

T = 320; C = T // 2
ARMS = {"synthetic_short": dict(max_len=45, real=0.0), "synthetic_long": dict(max_len=200, real=0.0), "synthetic_long_plus_real": dict(max_len=200, real=0.5)}
VISIBLE = 0.02          # a synthetic transition starts and ends where 2% of the change is visible, as a person would mark it


# ---------------------------------------------------------------- data
class Bank:
    """All development frames on the device, with their shots and real transitions."""
    def __init__(self, ds, vids, dev, min_shot=8):
        fr, self.shots, self.real, off = [], [], [], 0
        for v in vids:
            x = np.asarray(ds.frames(v)); n = min(len(x), ds.n(v)); fr.append(torch.from_numpy(np.array(x[:n]))); sc = ds.gt[v]
            for i, (s, e) in enumerate(sc):
                if min(e, n - 1) - s + 1 >= min_shot: self.shots.append((off + s, off + min(e, n - 1), off, off + n - 1, i + 1 < len(sc) and sc[i + 1][1] - sc[i + 1][0] + 1 >= min_shot and sc[i + 1][1] < n))
            self.real += [(off + a, off + b, off, off + n - 1) for a, b in S.bounds_of_scenes(sc) if b < n]; off += n
        self.frames = torch.cat(fr).permute(0, 3, 1, 2).contiguous().to(dev); self.dev = dev        # (N, 3, 27, 48) uint8
        self.shots, self.real = np.array(self.shots, np.int64), np.array(self.real, np.int64); ln = self.real[:, 1] - self.real[:, 0] - 1
        self.long, self.short = np.flatnonzero(ln >= 3), np.flatnonzero(ln < 3)


def reflect(x, lo, hi):
    """Indices folded back into [lo, hi]."""
    n = np.maximum(hi - lo, 1); y = np.mod(x - lo, 2 * n); return lo + np.where(y > n, 2 * n - y, y) * (hi > lo)


def plan(bank, B, rng, max_len):
    """Index plans of B synthetic windows: frame numbers of the old and new picture, mixing weight per frame, labels."""
    t = np.arange(T)[None]; k = rng.integers(0, len(bank.shots), B); A = bank.shots[k]
    nxt = (rng.random(B) < .5) & (A[:, 4] == 1); j = np.where(nxt, np.minimum(k + 1, len(bank.shots) - 1), rng.integers(0, len(bank.shots), B)); Z = bank.shots[j]
    m = np.where(rng.random(B) < .2, 0, np.floor(np.exp(rng.uniform(0, np.log(max_len + 1), B)))).astype(int)      # frames strictly between
    a = C - np.floor(rng.uniform(-2, m + 4)).astype(int); b = a + m + 1
    ra = np.minimum(m + 1, (A[:, 1] - A[:, 0]) // 2); rz = np.minimum(m + 1, (Z[:, 1] - Z[:, 0]) // 2)
    alone = (rng.random(B) < .3)[:, None]                                       # 30%: no other cut inside the window
    xa = (A[:, 1] - ra)[:, None] + t - a[:, None]; xz = (Z[:, 0] + rz)[:, None] + t - b[:, None]; col = lambda X, c: X[:, c][:, None]
    ia = np.where((t > a[:, None]) | alone, reflect(xa, col(A, 0), col(A, 1)), reflect(xa, col(A, 2), col(A, 3)))
    iz = np.where((t < b[:, None]) | alone, reflect(xz, col(Z, 0), col(Z, 1)), reflect(xz, col(Z, 2), col(Z, 3)))
    u = np.clip((t - a[:, None]) / (b - a)[:, None], 0, 1); s = rng.random(B)[:, None]; g = np.exp(rng.uniform(-.5, .5, B))[:, None]
    w = np.where(s < .5, u, np.where(s < .75, u * u * (3 - 2 * u), u ** g)); kind = rng.choice(4, B, p=[.55, .2, .15, .10])   # dissolve, fade, wipe, push
    la = np.where(m > 0, T - 1 - np.argmax(w[:, ::-1] < VISIBLE, 1), a); lb = np.where(m > 0, np.argmax(w > 1 - VISIBLE, 1), b)
    la, lb = np.where((w < VISIBLE).any(1), la, 0), np.where((w > 1 - VISIBLE).any(1), lb, T - 1)
    return dict(ia=ia, iz=iz, w=w.astype(np.float32), kind=kind, a=np.clip(la, 0, T - 2), b=np.clip(lb, 1, T - 1), m=m)


def render(bank, p, rng):
    """(B, T, 3, 27, 48) float in 0..1 for one plan."""
    dev = bank.dev; B = len(p["m"]); g = lambda i: bank.frames[torch.from_numpy(i).to(dev)].float() / 255
    A, Z = g(p["ia"]), g(p["iz"]); w = torch.from_numpy(p["w"]).to(dev)[:, :, None, None, None]; k = torch.from_numpy(p["kind"]).to(dev)[:, None, None, None, None]
    out = (1 - w) * A + w * Z
    c = torch.from_numpy((rng.random(B) < .2).astype(np.float32)).to(dev)[:, None, None, None, None]
    fade = torch.where(w < .5, A * (1 - 2 * w) + c * 2 * w, c * (2 - 2 * w) + Z * (2 * w - 1))
    y, x = torch.meshgrid(torch.linspace(0, 1, 27, device=dev), torch.linspace(0, 1, 48, device=dev), indexing="ij")
    maps = torch.stack([x, 1 - x, y, 1 - y, (x + y) / 2, 1 - (x + y) / 2, ((x - .5) ** 2 + (y - .5) ** 2).sqrt() / .7072, 1 - ((x - .5) ** 2 + (y - .5) ** 2).sqrt() / .7072])
    mp = maps[torch.from_numpy(rng.integers(0, 8, B)).to(dev)][:, None, None]; soft = torch.from_numpy(rng.uniform(.01, .25, B).astype(np.float32)).to(dev)[:, None, None, None, None]
    z = ((w * (1 + soft) - mp) / soft).clamp(0, 1); wipe = (1 - z) * A + z * Z
    sh = (w * 48).round().long().expand(-1, -1, 3, 27, 1); xi = torch.arange(48, device=dev).expand(B, T, 3, 27, 48) + sh
    push = torch.where(xi < 48, A.gather(4, xi.clamp(max=47)), Z.gather(4, (xi - 48).clamp(0, 47)))
    out = torch.where(k == 1, fade, torch.where(k == 2, wipe, torch.where(k == 3, push, out)))
    w0, w1 = w <= 0, w >= 1; return torch.where(w0, A, torch.where(w1, Z, out))


def real_batch(bank, B, rng):
    k = np.where(rng.random(B) < .5, rng.choice(bank.long, B), rng.choice(bank.short, B)); r = bank.real[k]; m = r[:, 1] - r[:, 0] - 1
    a = C - np.floor(rng.uniform(-2, m + 4)).astype(int); i = reflect(r[:, :1] + np.arange(T)[None] - a[:, None], r[:, 2:3], r[:, 3:4])
    return bank.frames[torch.from_numpy(i).to(bank.dev)].float() / 255, np.clip(a, 0, T - 2), np.clip(a + m + 1, 1, T - 1)


def augment(x, a, b, rng):
    """Flip, reversed time (start and end swap), brightness, contrast, colour, a still logo, black bars and noise."""
    B, dev = len(x), x.device; u = lambda lo, hi, n=1: torch.from_numpy(rng.uniform(lo, hi, (B, 1, n, 1, 1)).astype(np.float32)).to(dev); pick = lambda p: torch.from_numpy(rng.random(B) < p).to(dev)
    f = pick(.5)[:, None, None, None, None]; x = torch.where(f, x.flip(4), x)
    r = rng.random(B) < .5; x = torch.where(torch.from_numpy(r).to(dev)[:, None, None, None, None], x.flip(1), x); a, b = np.where(r, T - 1 - b, a), np.where(r, T - 1 - a, b)
    x = (x - .5) * u(.7, 1.3) + .5 + u(-.12, .12) + u(-.05, .05, 3)
    logo = np.zeros((B, 1, 1, 27, 48), np.float32)
    for i in np.flatnonzero(rng.random(B) < .3): y0, x0 = rng.integers(0, 22), rng.integers(0, 38); logo[i, 0, 0, y0:y0 + 4, x0:x0 + 9] = rng.uniform(.4, 1)
    L = torch.from_numpy(logo).to(dev); x = x * (1 - L) + L * u(0, 1, 3)
    bars = pick(.15)[:, None, None, None, None]; y = torch.arange(27, device=dev)[None, None, None, :, None]; x = torch.where(bars & ((y < 3) | (y > 23)), torch.zeros_like(x), x)
    return (x + torch.randn_like(x) * u(0, .02)).clamp(0, 1), a, b


# ---------------------------------------------------------------- network
class Refiner(nn.Module):
    LAGS = (1, 2, 4, 8, 16, 32, 64)

    def __init__(self, d=64, e=96):
        super().__init__()
        c = lambda i, o, s: nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.GroupNorm(8, o), nn.GELU())
        self.enc = nn.Sequential(c(3, 24, 2), c(24, 48, 2), c(48, 64, 2), c(64, 64, 1), nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten(), nn.Linear(384, e))
        self.inp = nn.Conv1d(e + 2 * len(self.LAGS) + 2, d, 1)
        self.tcn = nn.ModuleList(nn.Sequential(nn.Conv1d(d, d, 3, padding=k, dilation=k), nn.GroupNorm(8, d), nn.GELU(), nn.Conv1d(d, d, 1)) for k in (1, 2, 4, 8, 16, 32, 64, 1, 2, 4))
        self.out = nn.Sequential(nn.GELU(), nn.Conv1d(d, 2, 1))
        t = torch.arange(T).float(); self.register_buffer("pos", torch.stack([torch.exp(-((t - C) / 3) ** 2 / 2), (t - C).abs() / C]))

    def forward(self, x):
        """x: (B, T, 3, 27, 48) in 0..1 -> (start logits, end logits), each (B, T)."""
        B = len(x); z = self.enc((x.flatten(0, 1) - .45) / .25).view(B, T, -1); q = F.normalize(z, dim=2); i = torch.arange(T, device=x.device)
        sim = [(q * q[:, (i + s * k).clamp(0, T - 1)]).sum(2) for k in self.LAGS for s in (-1, 1)]
        h = self.inp(torch.cat([z.transpose(1, 2), torch.stack(sim, 1), self.pos.expand(B, -1, -1).to(z.dtype)], 1))
        for f in self.tcn: h = h + f(h)
        y = self.out(h); return y[:, 0], y[:, 1]


def target(k, dev, sigma=1.0):
    t = torch.arange(T, device=dev)[None].float(); d = torch.exp(-((t - torch.as_tensor(k, device=dev)[:, None].float()) / sigma) ** 2 / 2); return d / d.sum(1, keepdim=True)


def decode(ls, le, centre=C, reach=3):
    """Best pair start < end under the sum of the two log-probabilities. The transition must touch the accepted cut in the centre
    of the window (+-reach frames), so the network cannot jump to another cut."""
    ls, le = ls.float().log_softmax(1), le.float().log_softmax(1); t = torch.arange(ls.shape[1], device=ls.device)
    ls, le = ls.masked_fill(t > centre + reach, -1e9), le.masked_fill(t < centre - reach, -1e9)
    m, i = ls.cummax(1); b = (m[:, :-1] + le[:, 1:]).argmax(1); return i.gather(1, b[:, None])[:, 0], b + 1


def train(bank, arm, seed, path, steps=2500, batch=32, lr=2e-3, log=print):
    """Trains one model and saves it to path; a finished model is loaded instead. Unfinished runs start again."""
    path, cfg = Path(path), ARMS[arm]; dev = bank.dev; torch.manual_seed(seed); rng = np.random.default_rng(1000 + seed); net = Refiner().to(dev)
    if path.is_file():
        d = torch.load(path, map_location=dev, weights_only=True)
        if d["arm"] == arm and d["seed"] == seed and d["steps"] == steps: net.load_state_dict(d["net"]); return net.eval(), d["log"]
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
    amp = str(dev).startswith("cuda"); sc = torch.amp.GradScaler("cuda", enabled=amp); hist, t0 = [], time.time(); net.train()
    for s in range(steps):
        nr = int(round(batch * cfg["real"])); ns = batch - nr; X, a, b = [], [], []
        if ns: p = plan(bank, ns, rng, cfg["max_len"]); X.append(render(bank, p, rng)); a.append(p["a"]); b.append(p["b"])
        if nr: x, ra, rb = real_batch(bank, nr, rng); X.append(x); a.append(ra); b.append(rb)
        x, a, b = augment(torch.cat(X), np.concatenate(a), np.concatenate(b), rng)
        with torch.autocast("cuda", torch.float16, enabled=amp):
            ls, le = net(x)
        loss = F.cross_entropy(ls.float(), target(a, dev)) + F.cross_entropy(le.float(), target(b, dev))
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update(); sch.step()
        if s == 20: log(f"{arm} seed {seed}: about {(time.time() - t0) / 21 * steps / 60:.1f} min for this model")
        if s % 100 == 99 or s == steps - 1:
            pa, pb = [k.cpu().numpy() for k in decode(ls, le)]; iou = np.mean([box_iou((i, j), (k, l)) for i, j, k, l in zip(a, b, pa, pb)]); hist.append(dict(step=s + 1, loss=round(loss.item(), 4), batch_iou=round(float(iou), 4)))
            if s % 300 == 299 or s == steps - 1: log(f"  step {s + 1}/{steps}  loss {loss.item():.3f}  IoU on this training batch {iou:.3f}  ({time.time() - t0:.0f} s)")
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name + ".part")
    torch.save(dict(arm=arm, seed=seed, steps=steps, net=net.state_dict(), log=hist), tmp); os.replace(tmp, path)
    return net.eval(), hist


def box_iou(x, y):
    i = min(x[1], y[1]) - max(x[0], y[0]); return max(i, 0) / (max(x[1], y[1]) - min(x[0], y[0]))


@torch.inference_mode()
def spans(nets, frames, cuts, batch=48):
    """New (start, end) for each accepted cut, with the cut's middle in the centre of the window (video ends reflected).
    Several networks are combined by adding their log-probabilities."""
    nets = nets if isinstance(nets, (list, tuple)) else [nets]; dev, n, out = next(nets[0].parameters()).device, len(frames), []
    for s in range(0, len(cuts), batch):
        c = np.array([(a + b) // 2 for a, b in cuts[s:s + batch]]); i = reflect(c[:, None] - C + np.arange(T)[None], np.zeros((1, 1), int), np.full((1, 1), n - 1))
        x = torch.from_numpy(np.stack([np.asarray(frames[r.min():r.max() + 1])[r - r.min()] for r in i])).to(dev).permute(0, 1, 4, 2, 3).float() / 255
        with torch.autocast("cuda", torch.float16, enabled=str(dev).startswith("cuda")): y = [f(x) for f in nets]
        a, b = decode(*[sum(k[j].float().log_softmax(1) for k in y) for j in (0, 1)]); out += [(int(p) - C + k, int(q) - C + k) for p, q, k in zip(a.cpu(), b.cpu(), c)]
    return out


def refine(nets, ds, base):
    """{video: scenes}: the accepted cuts of configuration ``base`` with the network's start and end."""
    r = {}
    for v in ds.vids:
        sc = ds.pred[v][base]; c = SP.cuts_of(sc); fr = ds.frames(v); n = max(ds.n(v), int(sc[-1][1]) + 1); r[v] = SP.respan(c, spans(nets, fr, c) if c else [], n)
    return r


def split_dev(ds, share=0.2, seed=0):
    """(train videos, held-back videos) of SHOT200, whole source groups. The held-back part chooses the arm."""
    g = sorted(set(ds.group[v] for v in ds.vids)); k = set(np.random.default_rng(seed).permutation(len(g))[:int(round(share * len(g)))]); held = {x for i, x in enumerate(g) if i in k}
    return [v for v in ds.vids if ds.group[v] not in held], [v for v in ds.vids if ds.group[v] in held]


def n_params(net): return sum(p.numel() for p in net.parameters())
