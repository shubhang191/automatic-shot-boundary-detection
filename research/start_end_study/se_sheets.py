"""Contact sheets: one row per event, ten pictures from just before to just after it."""
import io
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

COLS, ROWS, W = 10, 8, 150


def columns(e, n, margin=8):
    lo, hi = max(0, e["a"] - margin), min(n - 1, e["b"] + margin); return [int(round(x)) for x in np.linspace(lo, hi, COLS)]


def sheets(group, events, pics, n_of, out):
    """events: dicts with ds, v, a, b, note. pics: {(ds, v): {frame: picture bytes}}. Red frame: between a and b."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); files = []
    for s in range(0, len(events), ROWS):
        rows = []
        for e in events[s:s + ROWS]:
            P = pics[(e["ds"], e["v"])]; ims = [(i, Image.open(io.BytesIO(P[i])).convert("RGB")) for i in columns(e, n_of(e["ds"], e["v"]))]
            h = int(round(W * ims[0][1].height / ims[0][1].width)); row = Image.new("RGB", (COLS * (W + 4), h + 34), "white"); d = ImageDraw.Draw(row); t = e["a"] / 25
            d.text((4, 3), f"{e['ds'].upper()} {e['v']}  frames {e['a']}-{e['b']}  time {int(t // 60)}:{t % 60:05.2f}  {e['note']}", fill="black")
            for k, (i, im) in enumerate(ims):
                x = k * (W + 4) + 2; row.paste(im.resize((W, h), Image.BICUBIC), (x, 18))
                if e["a"] < i < e["b"] or (e["b"] == e["a"] + 1 and i in (e["a"], e["b"])): d.rectangle([x, 18, x + W - 1, 17 + h], outline=(220, 30, 30), width=3)
                d.text((x + 2, 19 + h), str(i), fill="black")
            rows.append(row)
        page = Image.new("RGB", (rows[0].width, sum(r.height for r in rows) + 22), "white"); ImageDraw.Draw(page).text((4, 5), f"{group}  ({s + 1}-{s + len(rows)} of {len(events)})", fill="black"); y = 22
        for r in rows: page.paste(r, (0, y)); y += r.height
        f = out / f"{group}_{s // ROWS + 1:02d}.jpg"; page.save(f, quality=82); files.append(f)
    return files
