import ast, os, sys
from pathlib import Path
import numpy as np
import pytest

RESEARCH = Path(__file__).resolve().parents[1]
REPO = RESEARCH.parents[1]
sys.path.insert(0, str(RESEARCH)); sys.path.insert(0, str(RESEARCH / "experiments"))


def extract_function(path, name, env=None):
    """Compile ONE function from a repository file without importing the file (so heavy imports such as ffmpeg are not needed)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = dict(np=np, **(env or {}))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


def extract_assignment(path, name):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.literal_eval(n.value)
    raise KeyError(name)


def random_scenes(rng, n_frames, n_cuts, gradual_share=0.3):
    cuts = sorted(rng.choice(np.arange(5, n_frames - 8), size=n_cuts, replace=False))
    scenes, start = [], 0
    for c in cuts:
        if c <= start + 1: continue
        g = int(rng.integers(2, 6)) if rng.random() < gradual_share else 1
        if c + g > n_frames - 2: continue
        scenes.append([start, int(c)]); start = int(c) + g
    scenes.append([start, n_frames - 1])
    return np.array(scenes, np.int64)


needs_data = pytest.mark.skipif(not os.environ.get("SBD_RESEARCH_DATA"), reason="SHOT200 research data not available (set SBD_RESEARCH_DATA)")
