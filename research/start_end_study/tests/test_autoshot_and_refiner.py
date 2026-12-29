import numpy as np
import pytest
torch = pytest.importorskip("torch"); pytest.importorskip("einops")
import se_autoshot, se_data as D, se_refiner as RF, se_spans as P
from conftest import fake_dataset, synthetic_video


def test_both_heads_repeat_the_existing_detector():
    """The one-hot curve must equal xd_detectors.AutoShot.probs; the second output is the many-hot layer of the same pass."""
    import xd_detectors
    torch.manual_seed(0); det = xd_detectors.AutoShot(None, dev="cpu", batch=2, model=xd_detectors.AutoShot.architecture()); F = synthetic_video(130, seed=2)[0]
    p, q = se_autoshot.both_heads(det, F); assert np.array_equal(p, det.probs(F)) and q.shape == p.shape and not np.allclose(p, q)


def test_cached_heads_resume(tmp_path):
    class Fake:
        batch, dev = 4, "cpu"
        windows = staticmethod(lambda n: [np.clip(np.arange(o - 25, o + 75), 0, n - 1) for o in range(0, n, 50)])
        def model(self, x): m = x.mean((1, 3, 4)) / 255; return m, -m
    F = synthetic_video(120, seed=1)[0]; f = tmp_path / "a/x.npz"; p, q = se_autoshot.cached_heads(Fake(), F, f); r = se_autoshot.cached_heads(None, F, f); assert np.array_equal(p, r[0]) and np.array_equal(q, r[1])


@pytest.fixture(scope="module")
def bank():
    d = fake_dataset("toy", k=2, n=900); return RF.Bank(d, d.vids, "cpu")


def test_made_up_transitions_have_the_labelled_ends(bank):
    """Outside [a, b] every frame is a pure picture of one shot; at a+1 and b-1 the change is visible."""
    rng = np.random.default_rng(0); p = RF.plan(bank, 48, rng, 60); x = RF.render(bank, p, rng); A = bank.frames[torch.from_numpy(p["ia"])].float() / 255; Z = bank.frames[torch.from_numpy(p["iz"])].float() / 255
    assert (p["b"] > p["a"]).all() and (p["m"] == 0).sum() > 2 and p["m"].max() > 20
    for i in range(48):
        a, b, m = p["a"][i], p["b"][i], p["m"][i]
        if not (0 < a and b < RF.T - 1): continue
        assert (x[i, :a + 1] - A[i, :a + 1]).abs().mean((1, 2, 3)).max() < .06 and (x[i, b:] - Z[i, b:]).abs().mean((1, 2, 3)).max() < .06
        if m == 0: assert b == a + 1
        assert (p["w"][i][a + 1:b] >= RF.VISIBLE).all() and (p["w"][i][a + 1:b] <= 1 - RF.VISIBLE).all()


def test_windows_centre_on_the_cut_and_labels_follow_flips(bank):
    rng = np.random.default_rng(1); x, a, b = RF.real_batch(bank, 32, rng); assert ((a - 3 <= RF.C) & (RF.C <= b + 3)).all()
    y, a2, b2 = RF.augment(x, a, b, rng); r = a2 != a; assert np.array_equal(b2[r], RF.T - 1 - a[r]) and (b2 - a2 == b - a).all() and 0 <= float(y.min()) and float(y.max()) <= 1


def test_decode_returns_ordered_pairs():
    ls, le = torch.randn(64, 20), torch.randn(64, 20); a, b = RF.decode(ls, le, 10, 3); assert (a < b).all() and (a <= 13).all() and (b >= 7).all(); a, b = RF.decode(ls, le, 10, 99); L = ls.log_softmax(1)[:, :, None] + le.log_softmax(1)[:, None]
    L = L.masked_fill(~torch.ones(20, 20).triu(1).bool(), -1e9).flatten(1); assert torch.equal(L.argmax(1), a * 20 + b)


def test_training_saves_resumes_and_keeps_decisions(bank, tmp_path):
    net, h = RF.train(bank, "synthetic_long_plus_real", 0, tmp_path / "m.pt", steps=3, batch=4, log=lambda *a: None); again, _ = RF.train(bank, "synthetic_long_plus_real", 0, tmp_path / "m.pt", steps=3, batch=4)
    assert all(torch.equal(x, y) for x, y in zip(net.state_dict().values(), again.state_dict().values())); d = fake_dataset("t", k=1, n=600); r = RF.refine([net, again], d, D.AUTOSHOT); v = d.vids[0]; assert len(r[v]) == len(d.pred[v][D.AUTOSHOT])
    one = RF.spans(net, d.frames(v), P.cuts_of(d.pred[v][D.AUTOSHOT])); assert one == RF.spans([net, again], d.frames(v), P.cuts_of(d.pred[v][D.AUTOSHOT]))


def test_held_back_videos_never_share_a_source_group():
    d = fake_dataset("t", k=10, n=300); d.group = {v: f"g{i // 2}" for i, v in enumerate(d.vids)}; a, b = RF.split_dev(d); assert set(a) | set(b) == set(d.vids) and b and not {d.group[v] for v in a} & {d.group[v] for v in b}
