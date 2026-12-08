"""Contact sheet of rendered pictures, for checking them: sheet.py OUT.png id [id ...]"""

import os
import sys

from PIL import Image, ImageDraw

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IMG = os.path.join(ROOT, "llm-art", "img")
out, ids = sys.argv[1], sys.argv[2:]
cols = 3 if len(ids) > 4 else 2
cell = 1500 // cols
rows = (len(ids) + cols - 1) // cols
sheet = Image.new("RGB", (cols * cell, rows * (cell * 3 // 4 + 16)), (128, 0, 128))
draw = ImageDraw.Draw(sheet)
for i, id in enumerate(ids):
    x, y = (i % cols) * cell, (i // cols) * (cell * 3 // 4 + 16)
    picture = Image.open(os.path.join(IMG, id + ".webp"))
    picture.thumbnail((cell - 4, cell * 3 // 4))
    sheet.paste(picture, (x, y + 16))
    draw.text((x + 2, y + 2), id, fill=(255, 255, 255))
sheet.save(out)
