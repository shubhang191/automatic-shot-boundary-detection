"""Builds the labelling pages: self-contained HTML files that open in Chrome without a server or an account."""
import base64, json, shutil, zipfile
from pathlib import Path
import xd_env
from se_data import HERE

PER_PAGE = 20


def build(items, pics, out, pack_name="start-end-v1"):
    """items from se_pick.pack_items, pics {(ds, v): {frame: WebP bytes}}. Writes page_01.html ..., RULES.md, one zip for the
    annotators, and key.json (which video each item is), which must NOT be given to annotators."""
    out = Path(out); shutil.rmtree(out / "pages", ignore_errors=True); (out / "pages").mkdir(parents=True); tpl = (HERE / "labelling_page.html").read_text("utf-8"); n = -(-len(items) // PER_PAGE); files = []
    if len({i["id"] for i in items}) != len(items): raise RuntimeError("item ids are not unique")
    for p in range(n):
        part = [dict(id=i["id"], first=i["first"] - i["lo"], f=[base64.b64encode(pics[(i["ds"], i["v"])][k]).decode() for k in range(i["lo"], i["hi"] + 1)]) for i in items[p * PER_PAGE:(p + 1) * PER_PAGE]]
        data = json.dumps(dict(pack=pack_name, page=p + 1, pages=n, items=part), separators=(",", ":"))
        f = out / "pages" / f"page_{p + 1:02d}.html"; f.write_text(tpl.replace("/*DATA*/null", data), "utf-8"); files.append(f)
    shutil.copyfile(HERE / "RULES.md", out / "pages" / "RULES.md"); z = out / "labelling_pages.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as h:
        for f in sorted((out / "pages").iterdir()): h.write(f, f"labelling_pages/{f.name}")
    xd_env.write_json(out / "key.json", dict(pack=pack_name, per_page=PER_PAGE, items=items)); return files, z
