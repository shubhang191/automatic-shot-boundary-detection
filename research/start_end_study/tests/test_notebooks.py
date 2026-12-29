import ast, builtins, importlib, importlib.util, json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("se_build_notebooks", ROOT / "build_notebooks.py"); BN = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(BN)      # the other study has a file of the same name
NBS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def code(p): return ["".join(c["source"]) for c in json.loads(p.read_text("utf-8"))["cells"] if c["cell_type"] == "code"]


def test_notebooks_match_the_builder():
    assert [p.name for p in NBS] == sorted(BN.NOTEBOOKS)
    for p in NBS: assert p.read_text("utf-8") == BN.render(*BN.NOTEBOOKS[p.name]), "run python build_notebooks.py"


@pytest.mark.parametrize("path", NBS, ids=lambda p: p.name[:2])
def test_cells_compile_and_names_exist(path):
    known = set(dir(builtins)) | {"display"}; mods = {}
    nbformat = pytest.importorskip("nbformat"); nbformat.validate(nbformat.read(path, 4))
    for i, c in enumerate(code(path)):
        tree = ast.parse(c); compile(tree, f"{path.name}#{i}", "exec")
        for n in ast.walk(tree):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    known.add(a.asname or a.name.split(".")[0])
                    if isinstance(n, ast.Import) and a.name.startswith(("se_", "xd_")): mods[a.asname or a.name] = importlib.import_module(a.name)
                    if isinstance(n, ast.ImportFrom) and n.module == "se_data": assert hasattr(importlib.import_module("se_data"), a.name)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store): known.add(n.id)
            elif isinstance(n, ast.FunctionDef): known.add(n.name); known |= {a.arg for a in n.args.args}
            elif isinstance(n, ast.Lambda): known |= {a.arg for a in n.args.args} | ({n.args.vararg.arg} if n.args.vararg else set())
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load): assert n.id in known, n.id
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in mods: assert hasattr(mods[n.value.id], n.attr), f"{n.value.id}.{n.attr}"


def test_notebooks_never_name_the_held_out_set_or_write_into_the_repo():
    for p in NBS:
        s = "\n".join(code(p)); assert not any(w in s for w in ("sealed", "heldout", "held-out", "git push", "git commit"))
