"""Figure review images.

pair OURS REF   our figure beside its reference, same height, one image.
sheet [DOCX]    every image from the built doc, in order, tiled and numbered on one sheet.
extract DOCX N  image N exactly as the doc embeds it.
Outputs go to .recovered/preview/ with a timestamp (the image viewer caches by path).
Run: /usr/bin/python3 -B contact_sheet.py ...
"""
import io
import re
import sys
import time
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw

D = Path(__file__).resolve().parent
OUT = D / ".recovered" / "preview"


def _out(name):
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / f"{name}_{time.strftime('%H%M%S')}.png"


def _white(img):
    img = img.convert("RGBA")
    bg = Image.new("RGBA", img.size, "white")
    return Image.alpha_composite(bg, img).convert("RGB")


def doc_figures(docx):
    """Images in document order (word/document.xml relationship order)."""
    with zipfile.ZipFile(docx) as z:
        rels = z.read("word/_rels/document.xml.rels").decode()
        target = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="(media/[^"]+)"', rels))
        target.update({k: v for v, k in re.findall(r'Target="(media/[^"]+)"[^>]*Id="(rId\d+)"', rels)})
        order = re.findall(r'r:embed="(rId\d+)"', z.read("word/document.xml").decode())
        return [_white(Image.open(io.BytesIO(z.read("word/" + target[r])))) for r in order if r in target]


def pair(ours, ref, h=520):
    imgs = [_white(Image.open(p)) for p in (ours, ref)]
    imgs = [i.resize((round(i.width * h / i.height), h)) for i in imgs]
    sheet = Image.new("RGB", (sum(i.width for i in imgs) + 60, h + 40), "white")
    x = 20
    for i in imgs:
        sheet.paste(i, (x, 20))
        x += i.width + 20
    return sheet


def contact(figs, cols=3, w=600):
    tiles = [f.resize((w, round(f.height * w / f.width))) for f in figs]
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    hs = [max(t.height for t in r) + 40 for r in rows]
    sheet = Image.new("RGB", (cols * (w + 20) + 20, sum(hs) + 20), "white")
    draw = ImageDraw.Draw(sheet)
    y, n = 20, 1
    for r, rh in zip(rows, hs):
        for c, t in enumerate(r):
            x = 20 + c * (w + 20)
            draw.text((x, y), str(n), fill="black")
            sheet.paste(t, (x, y + 16))
            draw.rectangle((x - 1, y + 15, x + t.width, y + 16 + t.height), outline="#D4D4D8")
            n += 1
        y += rh
    return sheet


def main(argv):
    mode = argv[0] if argv else "sheet"
    if mode == "pair":
        out = _out("pair_" + Path(argv[1]).stem)
        pair(argv[1], argv[2]).save(out)
    elif mode == "extract":
        out = _out(f"doc_fig{argv[2]}")
        doc_figures(argv[1])[int(argv[2]) - 1].save(out)
    else:
        out = _out("sheet")
        contact(doc_figures(argv[1] if len(argv) > 1 else D / "DESIGN_DOC.docx")).save(out)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
