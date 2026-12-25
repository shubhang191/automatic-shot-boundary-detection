"""Colab-side staging: checked copies of Drive inputs, checkpoints, and the RAI and BBC sources. No label or video is ever
written into the repository."""
import os, shutil
from pathlib import Path
import xd_env
import xd_labels as LB
import xd_media as MD

# role under $SBD_RESEARCH_DATA -> places under MyDrive where the file was found or used by earlier notebooks
SHOT200_SOURCES = {
    "drive/gt_scenes_dict_baseline_v2.pickle": ["AutoShotMain/gt_scenes_dict_baseline_v2.pickle", "AutoShot/gt_scenes_dict_baseline_v2.pickle",
                                               "SBD_Prototype/gt_scenes_dict_baseline_v2.pickle"],
    "drive/autoshot_probs_SHOT.npz": ["SBD_Prototype/autoshot_probs_SHOT.npz"],
    "drive/autoshot_results_optimized.json": ["AutoShotMain/optimized_run/autoshot_SHOT_results_optimized.json"],
    "drive/omni_v15_results.json": ["OmniShotCutMain/optimized_run/omnishotcut_SHOT_results_with_labels_v15.json"],
    "drive/omni_preview_results.json": ["OmniShotCutMain/optimized_run/omnishotcut_SHOT_results_with_labels.json"],
}
FRAME_CACHE = "AutoShotMain/optimized_run/frame_cache"
AUTOSHOT_CKPT = ["AutoShotMain/ckpt_0_200_0.pth"]
OMNI_CKPT = ["OmniShotCutMain/OmniShotCut_ckpt_v15.pth", "OmniShotCutMain/OmniShotCut_ckpt.pth", "SBD_Prototype/OmniShotCut_ckpt.pth"]


def show_paths(rows):
    """rows: [(what, path, required)]. Prints one line each; stops if a required path is missing."""
    bad = []
    for what, p, req in rows:
        ok = Path(p).exists(); print(f"{'OK      ' if ok else 'MISSING ' if req else 'optional'}  {what}: {p}")
        if req and not ok: bad.append(str(p))
    if bad:
        raise FileNotFoundError("fix these Drive paths first: " + "; ".join(bad))


def _first_match(mydrive, names, want):
    seen = []
    for n in names:
        p = Path(mydrive) / n
        if p.is_file():
            got = xd_env.sha256(p)
            if got == want: return p
            seen.append(f"{p} (SHA-256 {got[:12]}..., expected {want[:12]}...)")
    raise FileNotFoundError(f"no file with the pinned SHA-256 {want[:12]}... Looked at {names}. Different files found: {seen}")


def stage_shot200(mydrive, out, frames=True):
    """Local $SBD_RESEARCH_DATA folder: the five hash-checked input files and, if asked, the 191 frame caches."""
    import shot200_tables as S
    from sbdlab import data
    out = Path(out); (out / "drive").mkdir(parents=True, exist_ok=True); (out / "frames").mkdir(exist_ok=True)
    for role, names in SHOT200_SOURCES.items():
        want = data.EXPECTED_SHA256[role]; dst = out / role
        if not (dst.is_file() and xd_env.sha256(dst) == want):
            shutil.copyfile(_first_match(mydrive, names, want), dst)
    os.environ["SBD_RESEARCH_DATA"] = str(out); data.verify_inputs()
    if frames:
        ids = [v for v in sorted(data.load_gt()) if v not in S.EXCLUDED_9]
        for i, v in enumerate(ids):
            src, dst = Path(mydrive) / FRAME_CACHE / f"{v}.npy", out / "frames" / f"{v}.npy"
            if not (dst.is_file() and dst.stat().st_size == src.stat().st_size):
                shutil.copyfile(src, dst.with_suffix(".part")); os.replace(dst.with_suffix(".part"), dst)
            if i % 40 == 0: print(f"frame caches {i + 1}/{len(ids)}", flush=True)
        d = S.frame_cache_digest(ids)
        if d != S.CACHE_DIGEST_191:
            raise RuntimeError(f"the 191 frame caches differ from the published study (digest {d})")
        print("191 frame caches match the published digest")
    return out


def autoshot_checkpoint(mydrive, path=None):
    return _first_match(mydrive, [path] if path else AUTOSHOT_CKPT, xd_env.AUTOSHOT_CKPT_SHA256)


def omni_checkpoint(mydrive, path=None):
    """A Drive copy with the pinned hash, else the pinned Hugging Face revision."""
    try:
        return _first_match(mydrive, [path] if path else OMNI_CKPT, xd_env.OMNI_V15_CKPT_SHA256)
    except FileNotFoundError:
        if path: raise
        print("no matching Drive copy, downloading the pinned Hugging Face revision")
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(**xd_env.OMNI_HF); xd_env.check_sha(p, xd_env.OMNI_V15_CKPT_SHA256, "OmniShotCut v1.5 checkpoint")
    return Path(p)


def autoshot_parity(detector, mydrive, n_videos=3):
    """Runs AutoShot here on a few cached SHOT200 videos and compares with the stored probabilities of the study. This
    catches a changed torch behaviour or a wrong checkpoint before hours of inference. Needs stage_shot200 first."""
    import numpy as np
    import shot200_tables as S
    from sbdlab import data, scoring
    P = data.load_autoshot_probs(); rows = []
    for v in [v for v in sorted(P) if v not in S.EXCLUDED_9][::60][:n_videos]:
        F = np.load(Path(mydrive) / FRAME_CACHE / f"{v}.npy", allow_pickle=False); p = detector.probs(F); m = min(len(p), len(P[v]))
        same = np.array_equal(scoring.official_autoshot_scenes(p), scoring.official_autoshot_scenes(P[v]))
        rows.append(dict(video=v, frames=len(p), stored_frames=len(P[v]), max_abs_diff=float(np.abs(p[:m] - P[v][:m]).max()), same_shots=same))
    if not all(r["same_shots"] and r["max_abs_diff"] < 0.05 for r in rows):
        raise RuntimeError(f"AutoShot does not reproduce its stored SHOT200 output here: {rows}")
    return rows


def stage_rai(bench, drive_dir):
    """Sets the official RAI labels on the benchmark and returns {id: video path}. The ten label files are copied to
    <drive_dir>/labels so later sessions only need the zip while a video still has to be decoded."""
    drive_dir = Path(drive_dir); lab = drive_dir / "labels"; saved = {v: lab / f"{v}.txt" for v in bench.vids}
    need_video = any({"frames48.npy", "omni_v15.json"} & set(bench.missing(v)) for v in bench.vids); videos = {}
    if need_video or not all(p.is_file() for p in saved.values()):
        src = bench.scratch / "rai_source"
        if not (src / ".complete").is_file():
            shutil.rmtree(src, ignore_errors=True); MD.extract_zip(MD.rai_archive(drive_dir, bench.scratch), src); (src / ".complete").touch()
        videos, labels, rep = LB.find_rai_files(src, {v: bench.tv_videos[v]["num_frames"] for v in bench.vids})
        print("label files used:", {k: str(p.relative_to(src)) for k, p in sorted(labels.items(), key=lambda x: int(x[0]))})
        if rep["skipped"]: print("other files with a video number, not used:", rep["skipped"][:12])
        lab.mkdir(parents=True, exist_ok=True)
        for v, p in labels.items(): shutil.copyfile(p, saved[v])
    gt, info = LB.load_rai(saved); print("RAI label convention:", info["convention"])
    return videos, bench.set_labels(gt, info)


def finish(bench, P):
    """Stream/RAM check of the sbdv tool on the longest cached video, and the final integrity guard."""
    from sbdlab import scoring
    import xd_methods as ME
    v = max(P, key=lambda x: P[x]["frames"]); s = P[v]["scenes"]; bench.frames(v)
    r = ME.sbdv_cli_check(Path(os.environ["SBDV2_LIB"]).with_name("sbdv"), bench.scratch / f"{v}_frames48.npy",
                          scoring.bounds_of_scenes(s["01_autoshot_raw"]), s["03_autoshot_cpp"], bench.scratch / "cli")
    r = dict(video=v, frames=P[v]["frames"], **r); xd_env.write_json(bench.root / "results" / f"{bench.dataset}_sbdv2_stream_ram_check.json", r)
    return r
