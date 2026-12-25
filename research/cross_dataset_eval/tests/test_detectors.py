import sys
import numpy as np
import pytest
import torch
from conftest import synthetic_video
import xd_detectors as D
import xd_env


def test_autoshot_batches_equal_the_production_loop():
    from sbd_app.detectors.autoshot import window_indices
    torch.manual_seed(0); model = D.AutoShot.architecture().eval(); dev = D.device(); F = synthetic_video(230, seed=1)[0]
    p = D.AutoShot(None, dev=dev, batch=3, model=model).probs(F); want = []
    with torch.inference_mode():
        for idx in window_indices(len(F)):
            y = model(torch.from_numpy(F[idx].copy()).permute(3, 0, 1, 2).unsqueeze(0).float().to(dev)); y = y[0] if isinstance(y, tuple) else y
            want.append(torch.sigmoid(y).reshape(-1).cpu().numpy()[25:75])
    want = np.concatenate(want)[:len(F)]
    assert len(p) == len(F) and np.abs(p - want).max() < 1e-4


def test_omni_engine_reads_a_memory_map_window_by_window(tmp_path):
    """The pinned engine, unchanged, with a stub network: the same ranges from RAM and from a memory map via _OnDevice."""
    d = str(xd_env.REPO / "third_party" / "omnishotcut_legacy_v15"); sys.path.insert(0, d)
    engine = pytest.importorskip("sbd_omni_v15.engine")
    from types import SimpleNamespace
    seen = []

    class Net(torch.nn.Module):
        def forward(self, x):
            seen.append(tuple(x.shape)); g = torch.Generator().manual_seed(int(x.float().abs().sum().item()) % 2 ** 31); q = 12
            r = torch.zeros(1, q, 102); e = torch.sort(torch.randint(1, 101, (q,), generator=g)).values
            r[0, torch.arange(q), e] = 5.0
            return dict(intra_clip_logits=torch.rand(1, q, 5, generator=g), inter_clip_logits=torch.rand(1, q, 5, generator=g), pred_shot_logits=r, aux_outputs=[])
    V = np.random.default_rng(0).integers(0, 256, (730, 32, 48, 3), dtype=np.uint8); V.tofile(tmp_path / "v.raw")
    import xd_media as MD
    args = SimpleNamespace(max_process_window_length=100); m = MD.open_raw(tmp_path / "v.raw", 48, 32)
    a = engine._run_on_numpy(V, Net(), args, 10); k = len(seen); b = engine._run_on_numpy(m, D._OnDevice(Net(), "cpu"), args, 10)
    assert a == b and len(a[0]) > 10 and a[0][-1][1] == 730 and len(seen) == 2 * k == 16


def test_wrong_checkpoint_is_refused(tmp_path):
    (tmp_path / "x.pth").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="SHA-256"): D.AutoShot(tmp_path / "x.pth")
    with pytest.raises(RuntimeError, match="SHA-256"): D.OmniV15(tmp_path / "x.pth")
