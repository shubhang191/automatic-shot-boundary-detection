"""The eleven frozen configurations of the benchmark (plus the TinyCut close=3 decoder variant, 10b).

Every weight and threshold was fitted or chosen on SHOT200. Nothing in this file reads a RAI or BBC label.
"""
import gc, resource, subprocess, time
from pathlib import Path
import numpy as np
import xd_env
import xd_longvideo as LV
import x6_postprocessor as X6
from sbdlab import legacy, scoring

# id, name, detector family, the family's Raw configuration (reference of the paired comparisons)
CONFIGS = [
    ("01_autoshot_raw", "AutoShot Raw", "autoshot"),
    ("02_autoshot_hysteresis", "AutoShot Hysteresis", "autoshot"),
    ("03_autoshot_cpp", "AutoShot + C++ SBDV2", "autoshot"),
    ("04_autoshot_python", "AutoShot + Legacy Python", "autoshot"),
    ("05_autoshot_b3", "AutoShot + Frozen B3", "autoshot"),
    ("06_autoshot_b3_x6", "AutoShot + Frozen B3 + Frozen X6", "autoshot"),
    ("07_omni15_raw", "OmniShotCut v1.5 Raw", "omni"),
    ("08_omni15_cpp", "OmniShotCut v1.5 + C++ SBDV2", "omni"),
    ("09_omni15_python", "OmniShotCut v1.5 + Legacy Python", "omni"),
    ("10_tinycut_raw", "Clean TinyCut S Raw", "tinycut"),
    ("10b_tinycut_close3", "Clean TinyCut S (close=3 decoder)", "tinycut"),
    ("11_tinycut_cpp", "Clean TinyCut S + C++ SBDV2", "tinycut"),
]
NAMES = {c: n for c, n, _ in CONFIGS}
FAMILY = {c: f for c, _, f in CONFIGS}
RAW = {"autoshot": "01_autoshot_raw", "omni": "07_omni15_raw", "tinycut": "10_tinycut_raw"}


class Stage:
    """Wall time and peak memory of one stage. The kernel's peak counter is reset at the start (Linux); ``rss_peak_mb``
    includes memory-mapped file pages, which the kernel can drop, and everything the process already held (``rss_start_mb``)."""
    def __enter__(self):
        gc.collect(); self.reset = False
        try:
            Path("/proc/self/clear_refs").write_text("5"); self.reset = True
        except OSError:
            pass
        self.start = self._kb("VmRSS")
        try:
            import torch
            self.cuda = torch.cuda if torch.cuda.is_available() else None
        except ImportError:
            self.cuda = None
        if self.cuda: self.cuda.synchronize(); self.cuda.reset_peak_memory_stats()
        self.t = time.perf_counter(); return self

    @staticmethod
    def _kb(key):
        try:
            return next(int(x.split()[1]) for x in open("/proc/self/status") if x.startswith(key + ":"))
        except (OSError, StopIteration):
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    def __exit__(self, *exc):
        if self.cuda: self.cuda.synchronize()
        self.result = dict(seconds=time.perf_counter() - self.t, rss_start_mb=self.start / 1024, rss_peak_mb=self._kb("VmHWM") / 1024,
                           peak_was_reset=self.reset, gpu_peak_mb=self.cuda.max_memory_allocated() / 2 ** 20 if self.cuda else None)
        return False


class Verifiers:
    """All frozen verifiers, each checked against its pinned hash before it is opened."""
    def __init__(self, x6_path):
        import joblib
        import shot200_tables as S
        from sbdlab import tinycut
        import e05_autoshot_decoders as E5
        xd_env.check_pins(); xd_env.check_b3()
        self.engine, self.local = S.engine()
        assert abs(self.engine.info()["tau"] - xd_env.CPP_TAU) < 1e-9
        self.b3 = joblib.load(xd_env.FROZEN_B3); assert abs(self.b3["tau"] - xd_env.B3_TAU) < 1e-9
        self.x6, self.x6_manifest = X6.load(x6_path)
        assert self.x6["features"] == S.feature_names(self.local) and self.b3["features"] == self.x6["features"][:46]
        self.py_as, self.py_om = legacy.load_bundle("autoshot"), legacy.load_bundle("omni")
        _, self.V3, self.VO, _ = legacy.modules()
        self.L, _, self.decoder = tinycut.load(); self.hyst = E5.dec_hyst

    def signature(self):
        """Changes whenever a frozen artifact or the code that applies it changes; cached predictions are tied to it."""
        import hashlib
        parts = [xd_env.FROZEN_B3_SHA256, xd_env.GENERIC_SBDM_SHA256, self.x6_manifest["sha256"]] + [v[1] for v in legacy.BUNDLES.values()]
        parts += [xd_env.sha256(xd_env.HERE / f) for f in ("xd_methods.py", "xd_longvideo.py", "x6_postprocessor.py")]
        return hashlib.sha256("".join(parts).encode()).hexdigest()

    def cpp(self, frames, scenes):
        cuts = scoring.bounds_of_scenes(scenes)
        return np.asarray(self.engine.verify(frames, cuts=cuts)["scenes"]) if cuts else np.array([[0, len(frames) - 1]])

    def b3_x6(self, probs, frames):
        """(B3 scenes, B3 + X6 scenes, details, timings). X6 receives B3's keep mask and cannot change it."""
        n = len(frames)
        with Stage() as s1:
            ab, X = LV.b3_features(probs, frames, self.engine, self.local)
            keep = self.b3["model"].predict_proba(X)[:, 1] >= self.b3["tau"] if len(ab) else np.zeros(0, bool)
            native = scoring.scenes_from_cuts([tuple(x) for x in ab[keep]], n)
        with Stage() as s2:
            X59 = np.concatenate([X, LV.gradual_features(frames, ab)], 1) if len(ab) else np.zeros((0, X6.N_FEATURES), np.float32)
            r = X6.apply(self.x6, ab, keep, X59, n)
        assert np.array_equal(r["keep"], keep)
        info = dict(candidates=len(ab), kept=int(keep.sum()), native_skipped_overlaps=r["native_skipped_overlaps"], x6_skipped_overlaps=r["skipped_overlaps"])
        return native, r["scenes"], info, s1.result, s2.result

    def run(self, frames, autoshot_probs, omni, tinycut_probs):
        """All configurations for one video. frames: uint8 (T, 27, 48, 3), normally a memory map. Returns (predictions
        {config: scenes}, timings {config: stage}, details). Timings cover the step after the base detector's network."""
        n = len(frames); pr, tm = {}, {}
        if len(autoshot_probs) != n or len(tinycut_probs) != n or omni["ranges"][-1][1] != n:
            raise RuntimeError("a base-detector output does not have the length of the decoded video")

        def step(name, fn):
            with Stage() as s: pr[name] = np.asarray(fn(), np.int64).reshape(-1, 2)
            tm[name] = s.result
        p = np.asarray(autoshot_probs, np.float32)
        step("01_autoshot_raw", lambda: scoring.official_autoshot_scenes(p, xd_env.AUTOSHOT_THR))
        step("02_autoshot_hysteresis", lambda: self.hyst(p, xd_env.HYST_LO, xd_env.HYST_HI))
        step("03_autoshot_cpp", lambda: self.cpp(frames, pr["01_autoshot_raw"]))
        with LV.long_video_mode():
            step("04_autoshot_python", lambda: self.V3.verify3(p, LV.Frames48(frames), self.py_as)[0])
        pr["05_autoshot_b3"], pr["06_autoshot_b3_x6"], info, tm["05_autoshot_b3"], tm["06_autoshot_b3_x6"] = self.b3_x6(p, frames)

        def omni_raw():
            s = scoring.omni_to_gt_format(omni["ranges"], omni["intra"])
            return s if len(s) else np.array([[0, n - 1]])
        step("07_omni15_raw", omni_raw)
        step("08_omni15_cpp", lambda: self.cpp(frames, pr["07_omni15_raw"]))
        with LV.long_video_mode():
            step("09_omni15_python", lambda: self.VO.verify_omni(omni["ranges"], omni["intra"], omni["inter"], LV.Frames48(frames), self.py_om)[0])
        tc = lambda dec: self.L.scenes_from_bounds(self.L.decode(tinycut_probs, dec), n)
        step("10_tinycut_raw", lambda: tc(self.decoder))
        step("10b_tinycut_close3", lambda: tc(xd_env.TINYCUT_CLOSE3))
        step("11_tinycut_cpp", lambda: self.cpp(frames, pr["10_tinycut_raw"]))
        assert list(pr) == [c for c, _, _ in CONFIGS]
        return pr, tm, info


def sbdv_cli_check(binary, frames_npy, cuts, expected_scenes, workdir):
    """Runs the sbdv command line tool on the cached frames in RAM mode and in constant-memory stream mode. For each mode:
    exit code, seconds, peak memory of the child process, and whether the shots equal the library's. ``peak_rss_mb`` includes
    the memory-mapped frame file, which the kernel can drop; ``peak_private_mb`` (sampled) is what the tool itself holds."""
    work = Path(workdir); work.mkdir(parents=True, exist_ok=True)
    (work / "cuts.txt").write_text("".join(f"{a} {b}\n" for a, b in cuts)); out = {}
    want = np.asarray(expected_scenes).tolist()
    for mode in ("ram", "stream"):
        shots = work / f"{mode}.txt"; shots.unlink(missing_ok=True)
        cmd = [str(binary), "verify", "--model", str(xd_env.REPO / "third_party/sbdv2/models/generic_local.sbdm"), "--npy", str(frames_npy),
               "--cuts", str(work / "cuts.txt"), f"--{mode}", "--out", str(work / f"{mode}.json"), "--shots", str(shots)]
        t = time.perf_counter(); peak = private = 0
        with open(work / f"{mode}.err", "wb") as err:
            pr = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err)
            while pr.poll() is None:
                try:
                    st = dict(x.split(":", 1) for x in open(f"/proc/{pr.pid}/status") if x.startswith(("VmHWM", "RssAnon")))
                    peak = max(peak, int(st.get("VmHWM", "0").split()[0])); private = max(private, int(st.get("RssAnon", "0").split()[0]))
                except (OSError, ValueError):
                    pass
                time.sleep(0.002)
        got = [[int(x) for x in ln.split()[:2]] for ln in shots.read_text().splitlines() if ln.strip()] if shots.is_file() else None
        out[mode] = dict(exit_code=pr.returncode, seconds=time.perf_counter() - t, peak_rss_mb=peak / 1024, peak_private_mb=private / 1024, same_shots=got == want,
                         stderr=(work / f"{mode}.err").read_text(errors="replace")[-300:])
    return out
